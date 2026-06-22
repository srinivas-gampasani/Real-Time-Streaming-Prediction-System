# ============================================================
# Terraform — Real-Time Streaming Prediction System
# AWS Infrastructure: Kafka, SageMaker, Grafana, Autoscaling
# ============================================================
# NOTE: This is the IaC reference config used for the production
# AWS deployment. Run locally with: terraform init && terraform apply

terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
  backend "s3" {
    bucket = "srinivas-ml-tfstate"
    key    = "streaming-prediction/terraform.tfstate"
    region = "us-east-1"
  }
}

provider "aws" {
  region = var.aws_region
}

# ── Variables ──────────────────────────────────────────────

variable "aws_region"     { default = "us-east-1" }
variable "env"            { default = "production" }
variable "kafka_broker_count" { default = 3 }
variable "sagemaker_instance_type" { default = "ml.m5.xlarge" }

# ── MSK (Managed Kafka) Cluster ──────────────────────────────

resource "aws_msk_cluster" "prediction_stream" {
  cluster_name           = "streaming-prediction-${var.env}"
  kafka_version          = "3.5.1"
  number_of_broker_nodes = var.kafka_broker_count

  broker_node_group_info {
    instance_type   = "kafka.m5.large"
    client_subnets  = [aws_subnet.private_a.id, aws_subnet.private_b.id, aws_subnet.private_c.id]
    storage_info {
      ebs_storage_info { volume_size = 100 }
    }
  }

  encryption_info {
    encryption_in_transit {
      client_broker = "TLS"
      in_cluster    = true
    }
  }

  tags = { Environment = var.env, Project = "streaming-prediction" }
}

# ── SageMaker Model ────────────────────────────────────────────

resource "aws_sagemaker_model" "purchase_model" {
  name               = "purchase-propensity-${var.env}"
  execution_role_arn = aws_iam_role.sagemaker_role.arn

  primary_container {
    image          = "763104351884.dkr.ecr.us-east-1.amazonaws.com/tensorflow-inference:2.13-cpu"
    model_data_url = "s3://srinivas-ml-models/purchase-propensity/model.tar.gz"
    environment = {
      SAGEMAKER_PROGRAM        = "inference.py"
      SAGEMAKER_SUBMIT_DIRECTORY = "s3://srinivas-ml-models/purchase-propensity/sourcedir.tar.gz"
    }
  }
}

resource "aws_sagemaker_model" "fraud_model" {
  name               = "fraud-detection-${var.env}"
  execution_role_arn = aws_iam_role.sagemaker_role.arn

  primary_container {
    image          = "763104351884.dkr.ecr.us-east-1.amazonaws.com/sklearn:1.2-1-cpu-py3"
    model_data_url = "s3://srinivas-ml-models/fraud-detection/model.tar.gz"
  }
}

# ── SageMaker Endpoint Config (Multi-variant with Shadow) ────────

resource "aws_sagemaker_endpoint_configuration" "user_events_config" {
  name = "user-events-endpoint-config-${var.env}"

  production_variants {
    variant_name           = "production"
    model_name             = aws_sagemaker_model.purchase_model.name
    initial_instance_count = 1
    instance_type          = var.sagemaker_instance_type
    initial_variant_weight = 1.0
  }

  shadow_production_variants {
    variant_name           = "shadow"
    model_name             = aws_sagemaker_model.purchase_model.name
    initial_instance_count = 1
    instance_type          = var.sagemaker_instance_type
    initial_variant_weight = 0.1
  }
}

resource "aws_sagemaker_endpoint" "user_events" {
  name                 = "user-events-endpoint"
  endpoint_config_name = aws_sagemaker_endpoint_configuration.user_events_config.name
  tags = { Environment = var.env }
}

# ── SageMaker Autoscaling ──────────────────────────────────────

resource "aws_appautoscaling_target" "sagemaker_target" {
  max_capacity       = 10
  min_capacity       = 1
  resource_id        = "endpoint/${aws_sagemaker_endpoint.user_events.name}/variant/production"
  scalable_dimension = "sagemaker:variant:DesiredInstanceCount"
  service_namespace  = "sagemaker"
}

resource "aws_appautoscaling_policy" "sagemaker_policy" {
  name               = "target-tracking-${var.env}"
  policy_type        = "TargetTrackingScaling"
  resource_id        = aws_appautoscaling_target.sagemaker_target.resource_id
  scalable_dimension = aws_appautoscaling_target.sagemaker_target.scalable_dimension
  service_namespace  = aws_appautoscaling_target.sagemaker_target.service_namespace

  target_tracking_scaling_policy_configuration {
    target_value       = 70.0   # 70% invocations per instance
    scale_in_cooldown  = 300
    scale_out_cooldown = 90     # <90s scale-out response

    predefined_metric_specification {
      predefined_metric_type = "SageMakerVariantInvocationsPerInstance"
    }
  }
}

# ── Grafana on EC2 ──────────────────────────────────────────────

resource "aws_instance" "grafana" {
  ami           = "ami-0c55b159cbfafe1f0"
  instance_type = "t3.medium"
  subnet_id     = aws_subnet.public.id

  user_data = <<-EOF
    #!/bin/bash
    apt-get update
    apt-get install -y grafana prometheus
    systemctl enable grafana-server
    systemctl start grafana-server
  EOF

  tags = { Name = "grafana-${var.env}", Environment = var.env }
}

# ── Lambda Kafka Consumer ──────────────────────────────────────

resource "aws_lambda_function" "kafka_consumer" {
  function_name = "streaming-prediction-consumer-${var.env}"
  runtime       = "python3.11"
  handler       = "lambda_handler.handler"
  role          = aws_iam_role.lambda_role.arn
  filename      = "lambda_consumer.zip"
  timeout       = 30
  memory_size   = 512

  environment {
    variables = {
      SAGEMAKER_ENDPOINT_USER_EVENTS   = aws_sagemaker_endpoint.user_events.name
      KAFKA_BROKER                     = aws_msk_cluster.prediction_stream.bootstrap_brokers_tls
      SHADOW_PERCENTAGE                = "10"
    }
  }

  event_source_mapping {
    event_source_arn  = aws_msk_cluster.prediction_stream.arn
    function_name     = aws_lambda_function.kafka_consumer.arn
    starting_position = "LATEST"
    batch_size        = 100
    topics            = ["user-events", "fraud-signals", "demand-forecast"]
  }
}

# ── Outputs ─────────────────────────────────────────────────────

output "kafka_brokers"        { value = aws_msk_cluster.prediction_stream.bootstrap_brokers_tls }
output "sagemaker_endpoint"   { value = aws_sagemaker_endpoint.user_events.name }
output "grafana_url"          { value = "http://${aws_instance.grafana.public_ip}:3000" }
output "lambda_consumer_arn"  { value = aws_lambda_function.kafka_consumer.arn }
