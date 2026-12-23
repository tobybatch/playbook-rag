terraform {
  required_version = ">= 1.6"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.80, < 7.0"
    }
    local = {
      source  = "hashicorp/local"
      version = "~> 2.5"
    }
  }
}

# Everything goes to LocalStack. The keys are LocalStack's dummy credentials.
provider "aws" {
  region     = var.region
  access_key = "test"
  secret_key = "test"

  skip_credentials_validation = true
  skip_metadata_api_check     = true
  skip_requesting_account_id  = true
  s3_use_path_style           = true

  endpoints {
    iam    = var.localstack_endpoint
    lambda = var.localstack_endpoint
    logs   = var.localstack_endpoint
    s3     = var.localstack_endpoint
    sts    = var.localstack_endpoint
  }

  default_tags {
    tags = {
      project = "playbook-rag"
    }
  }
}
