# Nvidia DGX Spark Deployment

This repository contains the infrastructure-as-code configuration for deploying Apache Spark on Nvidia DGX systems.

## Overview

This project enables deployment and management of Apache Spark clusters optimized for Nvidia DGX infrastructure, leveraging GPU acceleration for distributed data processing and machine learning workloads.

## Features

- **GPU-Accelerated Spark**: Optimized Spark configuration for Nvidia DGX systems
- **Terraform Deployment**: Infrastructure automation using Terraform workspaces
- **Scalable Architecture**: Support for multi-node DGX cluster configurations
- **RAPIDS Integration**: Built-in support for RAPIDS libraries for GPU-accelerated analytics

## Prerequisites

- Nvidia DGX system(s) with CUDA-enabled GPUs
- Terraform >= 1.0
- Access to DGX infrastructure
- Valid credentials for deployment

## Quick Start

1. Clone this repository:
```bash
git clone https://github.com/yourusername/nvidia-dgx-spark.git
cd nvidia-dgx-spark
```

2. Initialize Terraform:
```bash
terraform init
```

3. Configure your workspace:
```bash
terraform workspace new <workspace-name>
terraform workspace select <workspace-name>
```

4. Deploy the infrastructure:
```bash
terraform plan
terraform apply
```

## Architecture

The deployment creates a Spark cluster optimized for DGX systems with:
- Spark master node
- Spark worker nodes with GPU support
- RAPIDS libraries for GPU-accelerated processing
- Network configuration optimized for high-bandwidth communication

## Configuration

Configuration files and variables are managed through Terraform workspaces. Each workspace represents a separate environment or deployment.

## Terraform Workspace Execution

This repository is designed to work with Terraform workspaces for managing multiple environments:

```bash
# Create a new workspace
terraform workspace new production

# Select workspace
terraform workspace select production

# Deploy
terraform apply
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License - See LICENSE file for details

## Support

For issues and questions, please open an issue in this repository.
