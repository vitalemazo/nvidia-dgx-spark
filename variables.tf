variable "cluster_name" {
  description = "Name of the DGX Spark cluster"
  type        = string
  default     = "dgx-spark-cluster"
}

variable "master_count" {
  description = "Number of Spark master nodes"
  type        = number
  default     = 1
}

variable "worker_count" {
  description = "Number of Spark worker nodes"
  type        = number
  default     = 3
}

variable "gpu_per_worker" {
  description = "Number of GPUs per worker node"
  type        = number
  default     = 8
}

variable "spark_version" {
  description = "Apache Spark version"
  type        = string
  default     = "3.5.0"
}

variable "rapids_version" {
  description = "RAPIDS version for GPU acceleration"
  type        = string
  default     = "23.12"
}
