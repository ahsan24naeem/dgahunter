#!/usr/bin/env bash
# One-time (idempotent) AWS setup for the live DGAHunter endpoint on a single EC2 instance.
#   AWS_PROFILE=dgahunter bash deploy/aws/setup_ec2.sh
# Creates:
#   * ECR repository `dgahunter` (keeps the last 3 images)
#   * EC2 instance `dgahunter-api` (t3.micro, Amazon Linux 2023, Docker, 2 GB swap) with an instance role
#     that can pull from ECR and be managed by SSM; security group open on 80/443 only (no SSH)
#   * GitHub OIDC provider + role `dgahunter-github-deploy`, assumable only from this repo's main branch,
#     allowed to push to the ECR repo and to run the deploy script on the instance via SSM
# Prints the GitHub secret/variables to set. Nothing secret is printed.
set -euo pipefail
REGION="${AWS_REGION:-us-east-1}"
REPO_SLUG="${GITHUB_REPO:-ahsan24naeem/dgahunter}"
INSTANCE_TYPE="${INSTANCE_TYPE:-t3.micro}"
NAME=dgahunter
HERE="$(cd "$(dirname "$0")" && pwd)"
export AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)

# --- ECR ------------------------------------------------------------------------------------------
aws ecr describe-repositories --repository-names "$NAME" >/dev/null 2>&1 \
  || aws ecr create-repository --repository-name "$NAME" >/dev/null
aws ecr put-lifecycle-policy --repository-name "$NAME" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"description":"keep last 3","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":3},"action":{"type":"expire"}}]}' >/dev/null
echo "ECR repo: $NAME"

# --- instance role ---------------------------------------------------------------------------------
if ! aws iam get-role --role-name "$NAME-ec2-role" >/dev/null 2>&1; then
  aws iam create-role --role-name "$NAME-ec2-role" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name "$NAME-ec2-role" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam attach-role-policy --role-name "$NAME-ec2-role" --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
fi
if ! aws iam get-instance-profile --instance-profile-name "$NAME-ec2-profile" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$NAME-ec2-profile" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$NAME-ec2-profile" --role-name "$NAME-ec2-role"
  sleep 10   # IAM propagation before the instance profile can be used
fi
echo "instance role: $NAME-ec2-role"

# --- security group (80/443 only) ---------------------------------------------------------------
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$NAME-web" Name=vpc-id,Values="$VPC" \
     --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name "$NAME-web" --description "DGAHunter API: HTTP/HTTPS" \
       --vpc-id "$VPC" --query GroupId --output text)
  for p in 80 443; do
    aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port "$p" --cidr 0.0.0.0/0 >/dev/null
  done
fi
echo "security group: $SG"

# --- instance ------------------------------------------------------------------------------------
INSTANCE=$(aws ec2 describe-instances --filters Name=tag:Name,Values="$NAME-api" \
           Name=instance-state-name,Values=pending,running,stopping,stopped \
           --query 'Reservations[0].Instances[0].InstanceId' --output text)
if [ "$INSTANCE" = "None" ]; then
  USER_DATA=$(mktemp)
  {
    echo '#!/bin/bash'
    echo 'set -eux'
    echo 'dnf install -y docker'
    echo 'systemctl enable --now docker'
    echo 'fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile'
    echo "echo '/swapfile none swap sw 0 0' >> /etc/fstab"
    echo 'mkdir -p /opt/dgahunter'
    echo "cat > /opt/dgahunter/deploy.sh <<'DEPLOY_EOF'"
    cat "$HERE/deploy.sh"
    echo 'DEPLOY_EOF'
    echo 'chmod +x /opt/dgahunter/deploy.sh'
  } > "$USER_DATA"
  INSTANCE=$(aws ec2 run-instances \
    --image-id resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
    --instance-type "$INSTANCE_TYPE" \
    --iam-instance-profile Name="$NAME-ec2-profile" \
    --security-group-ids "$SG" \
    --associate-public-ip-address \
    --metadata-options HttpTokens=required,HttpEndpoint=enabled \
    --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":20,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
    --user-data "file://$USER_DATA" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME-api}]" \
    --query 'Instances[0].InstanceId' --output text)
  rm -f "$USER_DATA"
  aws ec2 wait instance-running --instance-ids "$INSTANCE"
fi
IP=$(aws ec2 describe-instances --instance-ids "$INSTANCE" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "instance: $INSTANCE ($INSTANCE_TYPE), public IP $IP"

# --- GitHub OIDC deploy role -----------------------------------------------------------------------
OIDC_ARN="arn:aws:iam::$ACCOUNT:oidc-provider/token.actions.githubusercontent.com"
aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$OIDC_ARN" >/dev/null 2>&1 \
  || aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
       --client-id-list sts.amazonaws.com --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 >/dev/null
# GitHub sends either the classic subject (repo:<owner>/<repo>:...) or, for repos using immutable subjects,
# repo:<owner>@<owner-id>/<repo>@<repo-id>:... -- accept both, for the main branch only.
IDS=$(curl -sf "https://api.github.com/repos/$REPO_SLUG" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['owner']['id'], d['id'])")
read -r OWNER_ID REPO_ID <<< "$IDS"
IMMUTABLE_SLUG="${REPO_SLUG%%/*}@$OWNER_ID/${REPO_SLUG##*/}@$REPO_ID"
TRUST=$(cat <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Federated":"$OIDC_ARN"},
 "Action":"sts:AssumeRoleWithWebIdentity","Condition":{
  "StringEquals":{"token.actions.githubusercontent.com:aud":"sts.amazonaws.com",
                  "token.actions.githubusercontent.com:sub":["repo:$REPO_SLUG:ref:refs/heads/main",
                                                             "repo:$IMMUTABLE_SLUG:ref:refs/heads/main"]}}}]}
EOF
)
POLICY=$(cat <<EOF
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":"ecr:GetAuthorizationToken","Resource":"*"},
 {"Effect":"Allow","Action":["ecr:BatchCheckLayerAvailability","ecr:InitiateLayerUpload","ecr:UploadLayerPart",
   "ecr:CompleteLayerUpload","ecr:PutImage","ecr:BatchGetImage","ecr:GetDownloadUrlForLayer"],
  "Resource":"arn:aws:ecr:$REGION:$ACCOUNT:repository/$NAME"},
 {"Effect":"Allow","Action":"ssm:SendCommand","Resource":[
   "arn:aws:ec2:$REGION:$ACCOUNT:instance/$INSTANCE","arn:aws:ssm:$REGION::document/AWS-RunShellScript"]},
 {"Effect":"Allow","Action":["ssm:GetCommandInvocation","ssm:ListCommandInvocations"],"Resource":"*"}]}
EOF
)
if aws iam get-role --role-name "$NAME-github-deploy" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$NAME-github-deploy" --policy-document "$TRUST"
else
  aws iam create-role --role-name "$NAME-github-deploy" --assume-role-policy-document "$TRUST" >/dev/null
fi
aws iam put-role-policy --role-name "$NAME-github-deploy" --policy-name deploy --policy-document "$POLICY"
echo "GitHub deploy role: $NAME-github-deploy"

cat <<EOF

Set on GitHub (Settings -> Secrets and variables -> Actions), or with gh:
  gh secret set   AWS_ROLE_ARN    --body arn:aws:iam::<account>:role/$NAME-github-deploy
  gh variable set AWS_REGION      --body $REGION
  gh variable set EC2_INSTANCE_ID --body $INSTANCE
  gh variable set APP_URL         --body https://${IP//./-}.sslip.io
EOF
