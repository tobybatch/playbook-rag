# The Lambda version of the silos and orchestrator, in LocalStack.
# Run from the project folder as  make -C localstack <target>  (or cd localstack).

TF := terraform -chdir=terraform

.PHONY: up build deploy urls ask logs down destroy

up:        ## start LocalStack (needs LOCALSTACK_AUTH_TOKEN)
	docker compose up -d
	@echo "Waiting for LocalStack..."
	@until curl -sf http://localhost:4566/_localstack/health >/dev/null; do sleep 2; done
	@echo "LocalStack is up."

build:     ## package build/lambda/silo.zip and orchestrator.zip
	cd .. && uv run localstack/build_lambdas.py

deploy: build   ## build, then create or update everything in LocalStack
	$(TF) init -input=false
	$(TF) apply -input=false -auto-approve

urls:      ## show the orchestrator and silo URLs
	@$(TF) output

ask:       ## e.g. make ask Q="How do I make bronze?"
	@curl -s -X POST "$$($(TF) output -raw orchestrator_url)api/ask" \
	  -H 'Content-Type: application/json' \
	  -d "$$(python3 -c 'import json,sys; print(json.dumps({"question": sys.argv[1], "silo": "auto"}))' "$(Q)")" \
	  | python3 -c "import json,sys; r=json.load(sys.stdin); print(r.get('error') or '[%s] %s\n\n%s' % (r['silo'], r['reason'], r['answer'] or '(no silo chosen)'))"

logs:      ## follow LocalStack's log (function output goes to CloudWatch Logs)
	docker compose logs -f localstack

destroy:   ## remove the functions and bucket, keep LocalStack running
	$(TF) destroy -input=false -auto-approve

down:      ## stop LocalStack (everything in it is lost)
	docker compose down
	rm -f terraform/terraform.tfstate terraform/terraform.tfstate.backup
