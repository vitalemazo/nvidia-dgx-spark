output "workspace" {
  description = "Current Terraform workspace"
  value       = terraform.workspace
}

output "cluster_name" {
  description = "Name of the deployed cluster"
  value       = var.cluster_name
}

output "deployment_info" {
  description = "Deployment configuration details"
  value = {
    master_count   = var.master_count
    worker_count   = var.worker_count
    gpu_per_worker = var.gpu_per_worker
    spark_version  = var.spark_version
    rapids_version = var.rapids_version
  }
}
