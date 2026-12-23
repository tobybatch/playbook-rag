output "orchestrator_url" {
  description = "Open this in a browser for the orchestrator page; POST /api/ask for JSON."
  value       = aws_lambda_function_url.orchestrator.function_url
}

output "silo_urls" {
  description = "Each silo function's URL (GET /health, GET /info, POST /search, POST /ask)."
  value       = { for name, url in aws_lambda_function_url.silo : name => url.function_url }
}

output "silo_registry" {
  description = "silos.json for the functions, for silo_client.py and orchestrator.py --registry."
  value       = local_file.registry.filename
}

output "model" {
  value = "${local.llm_env["LLM_MODEL"]} via ${var.llm_provider}"
}
