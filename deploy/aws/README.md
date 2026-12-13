# Deploying to AWS (ECS Fargate)

One gateway task behind an Application Load Balancer, in private subnets, with:

- **Secrets** (Anthropic keys, app keys, admin key) in AWS Secrets Manager, injected as
  environment variables by ECS. Nothing secret is in the image or the task definition.
- **The usage ledger** (SQLite) on an EBS volume attached to the task, so budgets survive a
  restart. `volumes[].configuredAtLaunch` in the task definition is filled in by the service.
- **Traces** sent over OTLP to an AWS Distro for OpenTelemetry (ADOT) sidecar, which forwards them
  to AWS X-Ray. Point the collector at another backend (Honeycomb, Grafana Tempo) by changing its config.
- **Metrics**: Amazon Managed Service for Prometheus scrapes `/metrics`; Amazon Managed Grafana
  imports `deploy/grafana/dashboards/llm-gateway.json` unchanged.
- **Logs** to CloudWatch Logs.

## Why one task

Caches, budget counters and circuit breakers live in process memory (see DECISIONS.md). Two
tasks would each enforce the whole daily budget and each warm their own cache. One 1 vCPU task
handles the load-test target (100+ req/s) with headroom; the load test results are in
`loadtest/results/`. To scale out, the next step is moving budgets and the exact cache to
ElastiCache (Redis); that is listed in PROJECT_PLAN.md as out of scope for version 1.

The service runs with `desiredCount: 1`, `minimumHealthyPercent: 0` and
`maximumPercent: 100`, so a deploy never runs two tasks against one ledger.

## Steps

Replace `ACCOUNT_ID`, `REGION` and `VERSION`.

```bash
# 1. Image
aws ecr create-repository --repository-name llm-gateway
aws ecr get-login-password | docker login --username AWS --password-stdin ACCOUNT_ID.dkr.ecr.REGION.amazonaws.com
docker build -t ACCOUNT_ID.dkr.ecr.REGION.amazonaws.com/llm-gateway:VERSION .
docker push ACCOUNT_ID.dkr.ecr.REGION.amazonaws.com/llm-gateway:VERSION

# 2. Secrets (one per value; generate app keys with `llm-gateway new-key`)
aws secretsmanager create-secret --name llm-gateway/anthropic-primary --secret-string "$ANTHROPIC_API_KEY"
# ... anthropic-secondary, key-coverage, key-triage, key-extract, admin

# 3. Log group and task definition
aws logs create-log-group --log-group-name /ecs/llm-gateway
aws ecs register-task-definition --cli-input-json file://deploy/aws/task-definition.json

# 4. Service (cluster, ALB target group on port 8080 with health check /healthz,
#    and an EBS volume configuration for "gateway-data")
aws ecs create-service --cluster llm --service-name llm-gateway --task-definition llm-gateway \
  --desired-count 1 --launch-type FARGATE \
  --deployment-configuration "minimumHealthyPercent=0,maximumPercent=100" \
  --network-configuration "awsvpcConfiguration={subnets=[subnet-a,subnet-b],securityGroups=[sg-gateway],assignPublicIp=DISABLED}" \
  --load-balancers "targetGroupArn=arn:aws:elasticloadbalancing:...,containerName=gateway,containerPort=8080" \
  --volume-configurations '[{"name":"gateway-data","managedEBSVolume":{"roleArn":"arn:aws:iam::ACCOUNT_ID:role/ecsInfrastructureRole","sizeInGiB":20,"volumeType":"gp3","filesystemType":"ext4"}}]'
```

The execution role needs `secretsmanager:GetSecretValue` on `llm-gateway/*` and the usual ECR and
CloudWatch Logs permissions. The task role needs `xray:PutTraceSegments` for the ADOT sidecar.

Keep the ALB internal (the callers are Projects 1-3 in the same VPC) or, if it must be public,
put it behind TLS and restrict `/admin/*`, `/dashboard` and `/metrics` with a listener rule.

## Pointing Projects 1-3 at it

Each project sets two environment variables and changes no code:

```bash
ANTHROPIC_BASE_URL=https://llm-gateway.internal.example
ANTHROPIC_API_KEY=<that app's gateway key>
```

## Not done here

This guide and the task definition were written, not run: this repository has no AWS account
attached. The container itself is built and smoke-tested in CI (`.github/workflows/ci.yml`).
