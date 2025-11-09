terraform {
  required_version = ">= 1.0"

  required_providers {
    null = {
      source  = "hashicorp/null"
      version = "~> 3.0"
    }
  }
}

# Terraform workspace configuration
# Use 'terraform workspace' commands to manage deployments

locals {
  workspace_name = terraform.workspace

  # Common tags for all resources
  common_tags = {
    Project     = "nvidia-dgx-spark"
    Environment = terraform.workspace
    ManagedBy   = "terraform"
  }
}

# Placeholder for DGX Spark deployment configuration
# Add your specific provider and resource configurations here
