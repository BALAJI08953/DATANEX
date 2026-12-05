# Free Oracle Cloud API setup

This deploys the FastAPI service onto an Oracle Cloud Always Free Ubuntu VM. SQLite, datasets, and uploads live under `/var/lib/datanex` on the VM's persistent boot volume. Caddy obtains HTTPS for the VM's public IP using the free `sslip.io` DNS service.

## 1. Create the free VM

Create an Oracle Cloud Free Tier account and an **Always Free eligible** Ubuntu 24.04 VM. Use an Always Free compute shape and do not upgrade the tenancy or create paid resources. Oracle may require phone and payment-card verification during account creation. Always Free block storage is persistent, but Oracle documents idle-instance reclamation and capacity limits; this is a free hobby deployment, not an uptime guarantee.

In the instance's subnet security list or network security group, allow inbound TCP **22** from your IP and **80/443** from `0.0.0.0/0`. Keep port 8002 closed to the public internet; the API is exposed through Caddy over HTTPS.

## 2. Install DataNex

SSH into the VM as `ubuntu`, then run:

```bash
curl -fsSL https://raw.githubusercontent.com/BALAJI08953/DATANEX/main/deploy/oracle/bootstrap.sh -o /tmp/datanex-bootstrap.sh
sudo bash /tmp/datanex-bootstrap.sh
```

The script installs the API dependencies, creates a restricted Linux service account, stores application data on the VM's persistent disk, and configures systemd and Caddy. When it finishes, test the printed `https://<public-ip>.sslip.io/api/health` URL. Certificate provisioning can take a minute. If the health URL does not work, first verify the Oracle network security rules for ports 80 and 443.

## 3. Connect GitHub Pages

In the GitHub repository, open **Settings → Secrets and variables → Actions → Variables**, add `VITE_API_BASE_URL` with the exact API URL printed by the installer plus `/api`, then open **Actions → Deploy React frontend to GitHub Pages → Run workflow**. The API already allows the GitHub Pages origin and uses secure cross-site cookies in production.

The installer does not create an Oracle account, change billing settings, or expose SSH credentials. Do not send account passwords, payment-card data, or private SSH keys in chat.
