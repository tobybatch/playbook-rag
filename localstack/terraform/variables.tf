variable "localstack_endpoint" {
  description = "Where LocalStack's AWS API listens."
  type        = string
  default     = "http://localhost:4566"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "name_prefix" {
  description = "Start of every resource name."
  type        = string
  default     = "playbook-rag"
}

variable "llm_provider" {
  description = <<-EOT
    How the functions reach the model. "bedrock": through LocalStack's Bedrock,
    which passes the calls on to Ollama (needs a LocalStack plan with Bedrock).
    "ollama": straight to Ollama on your machine, for plans without Bedrock.
  EOT
  type        = string
  default     = "bedrock"

  validation {
    condition     = contains(["bedrock", "ollama"], var.llm_provider)
    error_message = "llm_provider must be \"bedrock\" or \"ollama\"."
  }
}

variable "model" {
  description = "Ollama model that answers and routes, with its tag as 'ollama list' shows it."
  type        = string
  default     = "qwen2.5:14b"
}

variable "ollama_url" {
  description = "Ollama as the Lambda containers see it. Only used when llm_provider = \"ollama\"."
  type        = string
  default     = "http://host.docker.internal:11434"
}

variable "silo_token" {
  description = "Optional bearer token the silo functions require (as SILO_TOKEN for silo_server.py)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "silo_memory_mb" {
  description = "Memory for each silo function. ONNX inference and Chroma need more than the default."
  type        = number
  default     = 2048
}

variable "silo_timeout" {
  description = "Seconds a silo function may take: a cold start plus a slow local model."
  type        = number
  default     = 300
}

variable "orchestrator_timeout" {
  description = "Seconds the orchestrator may take: routing plus a silo's answer."
  type        = number
  default     = 600
}
