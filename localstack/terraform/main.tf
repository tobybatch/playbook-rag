# The silos and the orchestrator as Lambda functions in LocalStack.
#
#   - one silo function per silo in silos.json, all from build/lambda/silo.zip;
#     each copies its index (data/<silo>/index, uploaded to S3) when it starts
#   - one orchestrator function serving orchestrator.py's page and /api/ask,
#     which invokes the silo functions directly
#   - a function URL for each, so you can open the page and test the silos
#
# Run localstack/build_lambdas.py first: this reads its zips and manifest.

locals {
  root      = abspath("${path.module}/../..")
  build_dir = "${local.root}/build/lambda"
  manifest  = jsondecode(file("${local.build_dir}/manifest.json"))

  silos = { for s in jsondecode(file("${local.root}/silos.json")).silos : s.name => s }

  # Every file of every silo's index, keyed "<silo>/<path inside index/>"
  index_files = merge([
    for name, _ in local.silos : {
      for f in fileset("${local.root}/data/${name}/index", "**") :
      "${name}/${f}" => { silo = name, path = "${local.root}/data/${name}/index/${f}" }
    }
  ]...)

  # Changes whenever a silo's index is rebuilt. It is passed to the function,
  # so a new index means new function instances, which copy the new index.
  index_version = {
    for name, _ in local.silos : name => sha1(join(",", [
      for key in sort([for k, v in local.index_files : k if v.silo == name]) :
      "${key}=${filemd5(local.index_files[key].path)}"
    ]))
  }

  llm_env = var.llm_provider == "bedrock" ? tomap({
    LLM_PROVIDER = "bedrock"
    LLM_MODEL    = "ollama.${var.model}" # LocalStack drops "ollama." and asks Ollama for the rest
    }) : tomap({
    LLM_PROVIDER = "ollama"
    LLM_MODEL    = var.model
    LLM_BASE_URL = var.ollama_url
  })
  common_env = merge(local.llm_env, var.silo_token == "" ? {} : { SILO_TOKEN = var.silo_token })

  zips = {
    silo         = "${local.build_dir}/silo.zip"
    orchestrator = "${local.build_dir}/orchestrator.zip"
  }
}

# --- storage: function code and the silo indexes ---------------------------

resource "aws_s3_bucket" "artifacts" {
  bucket        = "${var.name_prefix}-artifacts"
  force_destroy = true
}

# The silo zip is too big to send to Lambda directly, so both go through S3.
resource "aws_s3_object" "code" {
  for_each    = local.zips
  bucket      = aws_s3_bucket.artifacts.id
  key         = "lambda/${each.key}.zip"
  source      = each.value
  source_hash = filemd5(each.value)
}

resource "aws_s3_object" "index" {
  for_each    = local.index_files
  bucket      = aws_s3_bucket.artifacts.id
  key         = "indexes/${each.key}"
  source      = each.value.path
  source_hash = filemd5(each.value.path)
}

# --- permissions -------------------------------------------------------------
# LocalStack doesn't enforce IAM unless asked to, but these are the
# permissions the functions really need.

data "aws_iam_policy_document" "assume_lambda" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "${var.name_prefix}-lambda"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

data "aws_iam_policy_document" "lambda" {
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["*"]
  }
  statement {
    sid       = "ReadIndexes"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.artifacts.arn}/indexes/*"]
  }
  statement {
    sid       = "ListIndexes"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.artifacts.arn]
  }
  statement {
    sid       = "Bedrock"
    actions   = ["bedrock:InvokeModel"] # what Converse needs
    resources = ["*"]
  }
  statement {
    sid       = "InvokeSilos"
    actions   = ["lambda:InvokeFunction"]
    resources = ["arn:aws:lambda:${var.region}:*:function:${var.name_prefix}-silo-*"]
  }
}

resource "aws_iam_role_policy" "lambda" {
  name   = "${var.name_prefix}-lambda"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda.json
}

# --- the silo functions --------------------------------------------------------

resource "aws_lambda_function" "silo" {
  for_each = local.silos

  function_name    = "${var.name_prefix}-silo-${each.key}"
  description      = "playbook-rag silo '${each.key}'"
  role             = aws_iam_role.lambda.arn
  runtime          = local.manifest.runtime
  architectures    = [local.manifest.architecture]
  handler          = "silo_lambda.handler"
  s3_bucket        = aws_s3_object.code["silo"].bucket
  s3_key           = aws_s3_object.code["silo"].key
  source_code_hash = filebase64sha256(local.zips.silo)
  memory_size      = var.silo_memory_mb
  timeout          = var.silo_timeout

  ephemeral_storage {
    size = 1024 # MB of /tmp, where the index is copied
  }

  environment {
    variables = merge(local.common_env, {
      SILO_NAME        = each.key
      SILO_DESCRIPTION = try(each.value.description, "")
      INDEX_BUCKET     = aws_s3_bucket.artifacts.id
      INDEX_PREFIX     = "indexes/${each.key}/"
      INDEX_VERSION    = local.index_version[each.key]
    })
  }

  depends_on = [aws_s3_object.index, aws_iam_role_policy.lambda]
}

resource "aws_lambda_function_url" "silo" {
  for_each           = aws_lambda_function.silo
  function_name      = each.value.function_name
  authorization_type = "NONE"
}

# --- the orchestrator --------------------------------------------------------

resource "aws_lambda_function" "orchestrator" {
  function_name    = "${var.name_prefix}-orchestrator"
  description      = "playbook-rag orchestrator: routes each question to a silo"
  role             = aws_iam_role.lambda.arn
  runtime          = local.manifest.runtime
  architectures    = [local.manifest.architecture]
  handler          = "orchestrator_lambda.handler"
  s3_bucket        = aws_s3_object.code["orchestrator"].bucket
  s3_key           = aws_s3_object.code["orchestrator"].key
  source_code_hash = filebase64sha256(local.zips.orchestrator)
  memory_size      = 512
  timeout          = var.orchestrator_timeout

  environment {
    variables = merge(local.common_env, {
      SILO_CATALOG = jsonencode([
        for name, s in local.silos : {
          name        = name
          description = try(s.description, "")
          function    = aws_lambda_function.silo[name].function_name
        }
      ])
    })
  }

  depends_on = [aws_iam_role_policy.lambda]
}

resource "aws_lambda_function_url" "orchestrator" {
  function_name      = aws_lambda_function.orchestrator.function_name
  authorization_type = "NONE"
}

# --- who may call the function URLs ------------------------------------------
# A URL with authorization_type = "NONE" also needs the function's own policy
# to allow anyone to call it (lambda:InvokeFunctionUrl and, since late 2025,
# lambda:InvokeFunction too). Without these, every request gets 403 Forbidden.

locals {
  url_functions = merge(
    { orchestrator = aws_lambda_function.orchestrator.function_name },
    { for name, f in aws_lambda_function.silo : "silo-${name}" => f.function_name },
  )
}

resource "aws_lambda_permission" "url_public" {
  for_each               = local.url_functions
  statement_id           = "FunctionURLAllowPublicAccess"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = each.value
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "url_invoke" {
  for_each      = local.url_functions
  statement_id  = "FunctionURLAllowInvokeAction"
  action        = "lambda:InvokeFunction"
  function_name = each.value
  principal     = "*"
}

# A silos.json for the silo functions' URLs, so the existing tools work against them:
#   uv run silo_client.py --registry build/lambda/silos.localstack.json
resource "local_file" "registry" {
  filename = "${local.build_dir}/silos.localstack.json"
  content = jsonencode({
    silos = [
      for name, s in local.silos : {
        name        = name
        description = try(s.description, "")
        url         = aws_lambda_function_url.silo[name].function_url
      }
    ]
  })
}
