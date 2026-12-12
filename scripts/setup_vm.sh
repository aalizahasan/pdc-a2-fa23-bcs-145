#!/usr/bin/env bash
# One-time setup of an Ubuntu 24.04 VM (e.g. AWS EC2 t3.medium, 4 GB RAM, 30 GB disk) that runs
# both Jenkins (port 8080) and the web app container (port 8000).  Run with:  sudo bash setup_vm.sh
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# 2 GB swap so Docker builds and Jenkins fit comfortably in 4 GB RAM
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

apt-get update
apt-get install -y ca-certificates curl git python3 python3-venv python3-pip fontconfig \
                   openjdk-21-jre-headless docker.io docker-buildx

# Jenkins LTS from the official repository (2026 signing key)
mkdir -p /etc/apt/keyrings
curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key -o /etc/apt/keyrings/jenkins-keyring.asc
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  > /etc/apt/sources.list.d/jenkins.list
apt-get update
apt-get install -y jenkins

# Kaggle CLI in its own virtualenv, available to every user (incl. jenkins)
python3 -m venv /opt/kaggle-venv
/opt/kaggle-venv/bin/pip install --quiet --upgrade pip kaggle six
ln -sf /opt/kaggle-venv/bin/kaggle /usr/local/bin/kaggle

# Jenkins and the ubuntu user may run docker
usermod -aG docker jenkins
id ubuntu >/dev/null 2>&1 && usermod -aG docker ubuntu
systemctl enable --now docker
systemctl restart jenkins

echo
echo "Versions:"; java -version 2>&1 | head -1; docker --version; kaggle --version || true
echo
echo "Jenkins is starting on port 8080. Initial admin password:"
for i in $(seq 1 30); do [[ -f /var/lib/jenkins/secrets/initialAdminPassword ]] && break; sleep 2; done
cat /var/lib/jenkins/secrets/initialAdminPassword || echo "(not created yet - run: sudo cat /var/lib/jenkins/secrets/initialAdminPassword)"
echo "Log out and back in (or run: newgrp docker) so the ubuntu user can use docker."
