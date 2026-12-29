# Running the collector on CSC cPouta

This guide sets up one small virtual machine (VM) on [cPouta](https://docs.csc.fi/cloud/pouta/) (CSC's OpenStack cloud). The VM runs the collector around the clock and the dashboard next to it. It is roadmap item [E3](../../docs/ROADMAP.md#e3-always-on-host-on-csc-cpouta), phase 1.

```
HSL MQTT ──► VM "tram-collector" (Ubuntu 24.04, standard.small)
               ├─ ingest     (Docker, restarts automatically)  ──► /srv/tram/data/raw/tram_YYYY-MM-DD.jsonl
               └─ dashboard  (Docker, port 8501, this VM only) ──► reached through an SSH tunnel
             /srv/tram = separate 25 GB volume, so the data outlives the VM
```

It takes about 30 minutes. The only things you need on your laptop are a browser and SSH, which is built into Windows.

## Cost

cPouta charges Billing Units (BU) from the project's allocation. Prices are from [CSC's billing page](https://docs.csc.fi/cloud/pouta/vm-flavors-and-billing/):

| Resource | Rate | Per month (730 h) |
|---|---|---|
| VM `standard.small`: 2 vCPU, 1.9 GiB RAM, 80 GB disk | 0.52 BU/h | ≈ 380 BU |
| Floating (public) IP | 0.2 BU/h | ≈ 146 BU |
| 25 GB standard volume | 3.6 BU per TiB-hour | ≈ 64 BU |
| **Total** | | **≈ 590 BU/month** |

Check the project's remaining BUs at [my.csc.fi](https://my.csc.fi) (project 2022568). A VM keeps using BUs when it is shut off. Only deleting it stops the charge. Volumes and floating IPs are charged while they exist, whether or not they're attached.

The collector stores about 12 MB per hour while trams are running, which is about 7 GB per month. So 25 GB lasts about three months. Compressing finished days (roadmap item E2) will stretch that a lot, and the volume can be enlarged later.

## Two ways to create the resources

- **Web interface:** steps 2–5 below.
- **Command line:** [provision.sh](provision.sh) does steps 2–5 with the OpenStack CLI, and is safe to re-run. It needs an *application credential*: cPouta requires multi-factor login, so the CLI uses an application credential instead of your password.
  1. At <https://pouta.csc.fi>, open **Identity → Application Credentials → Create Application Credential**.
  2. Name it `tram-cli` and set an expiry date (a few months out). Leave *Secret* empty so one is generated. Leave *Unrestricted* unticked.
  3. Click **Download clouds.yaml**. The secret is shown only once.
  4. Save the file as `~/.config/openstack/clouds.yaml`. It contains a secret, so keep it outside the repository.
  5. Run the script (in Git Bash on Windows):

  ```bash
  pip install python-openstackclient                 # once, preferably in its own virtualenv
  export OS_CLOUD=openstack                          # the cloud name inside clouds.yaml
  bash deploy/cpouta/provision.sh <your-ip>/32       # prints the SSH config to add; then go to step 6
  ```

## 1. Create an SSH key (laptop, PowerShell)

```powershell
ssh-keygen -t ed25519 -f $HOME\.ssh\cpouta
Get-Content $HOME\.ssh\cpouta.pub      # copy this single line
```

## 2. Log in and import the key

1. Open <https://pouta.csc.fi> and log in with your CSC account (multi-factor authentication is required). Select project **2022568**.
2. **Compute → Key Pairs → Import Public Key.** Name it `cpouta` and paste the line from step 1.
   The key is added only when a VM is created. It can't be added to an existing VM later.

## 3. Allow SSH from your own IP address only

1. Find your public IP address, for example by opening <https://ifconfig.me>.
2. **Network → Security Groups → Create Security Group**, named `tram-ssh`.
3. **Manage Rules → Add Rule.** Rule: **SSH**. CIDR: `<your-ip>/32`.

Add one rule for each network you work from, such as home and university. If SSH later hangs with "Connection timed out", your IP has probably changed: add a rule for the new one. Don't use `0.0.0.0/0`. CSC calls opening a port to everyone a bad practice. The VM doesn't need any other open port, because the dashboard is reached through SSH.

## 4. Launch the VM

**Compute → Instances → Launch Instance:**

| Step | Setting |
|---|---|
| Details | Instance name `tram-collector` |
| Source | Boot source **Image**, choose **Ubuntu-24.04**. Set *Create New Volume* to **No** if it is offered: the flavor's 80 GB disk is enough for the system. |
| Flavor | `standard.small` |
| Networks | The project's default network |
| Security Groups | `default` and `tram-ssh` |
| Key Pair | `cpouta` |
| Configuration | Leave empty. Setup runs over SSH in step 7. |

Then use the instance's **Actions → Associate Floating IP**. If no IP is listed, use **+** to allocate one. Note the IP address.

## 5. Create and attach the data volume

1. **Volumes → Create Volume.** Name `tram-data`, size **25 GiB**, default volume type.
2. Use the arrow next to *Edit Volume* and choose **Manage Attachments → Attach to Instance → `tram-collector`**.

## 6. Connect

Add this to `$HOME\.ssh\config` on your laptop. Create the file if it doesn't exist.

```
Host tram
    HostName <floating-ip>
    User ubuntu
    IdentityFile ~/.ssh/cpouta
    LocalForward 8501 localhost:8501
```

Then run `ssh tram`. The `LocalForward` line also forwards the dashboard to your laptop while you're connected.

## 7. Install and start (on the VM)

```bash
lsblk                       # find the 25G disk with no mount point; usually vdb
git clone https://github.com/girimohan/helsinki-tram-mlops.git
cd helsinki-tram-mlops
sudo bash deploy/cpouta/setup.sh /dev/vdb
```

The [script](setup.sh) does the following:
1. Installs Docker.
2. Formats the volume, but only if it is completely blank.
3. Mounts the volume at `/srv/tram`, and remounts it automatically after a reboot.
4. Writes `.env` so Compose stores data on the volume.
5. Builds the image and starts `ingest` and `dashboard`.

The script is safe to run again.

## 8. Check that it works

```bash
docker compose logs --tail 5 ingest     # "N records written", rising every 10 s
ls -lh /srv/tram/data/raw               # today's file growing
```

While `ssh tram` is connected, open <http://localhost:8501> on your laptop to see the Live view.

Log out and back in once so that `docker` works without `sudo`.

## Day-to-day operations

| Task | Command (on the VM, in `~/helsinki-tram-mlops`) |
|---|---|
| Deploy new code | Automatic: push to `main`, and the VM deploys once CI passes (see below). Re-run `sudo bash deploy/cpouta/setup.sh` after changing anything in `deploy/`. |
| Deploy history | `journalctl -u tram-autodeploy -n 30` |
| Collector status | `docker compose ps` and `docker compose logs --tail 20 ingest` (positions and stop events) or `gtfsrt` (alerts and trip updates) |
| Live accuracy | `docker compose exec forecaster python -m tram_mlops.monitoring` (model vs persistence, last hour and 24 h) |
| Disk space | `df -h /srv/tram` |
| Copy data to the laptop | On the laptop: `scp "tram:/srv/tram/data/raw/tram_2026-11-*" data/raw/` (days older than yesterday are `.jsonl.gz`) |
| Processing | Automatic: `tram-process.timer` runs `docker compose run --rm process` at half past every hour. It gzips raw days older than yesterday (about 8× smaller) and rebuilds only the day partitions whose raw file changed. Log: `journalctl -u tram-process -n 30` |
| Collection gaps | On the dashboard's System page. The hourly job ends by checking for new gaps and repeated failures and reports to Healthchecks.io ([Alerts](#alerts)). Also logged: `journalctl -u tram-process \| grep ALERT` |
| Reprocess days | `docker compose run --rm process python -m tram_mlops.process --since 2026-11-10` (or `--rebuild` for all) |
| Train | On the laptop for now (`train_days` in the config bounds the memory). Scheduled retraining comes with roadmap item E7. |
| Stop collecting | `docker compose stop ingest` |
| Apply OS updates | Ubuntu installs security updates automatically. Run `sudo reboot` now and then for kernel updates; the services start again by themselves. |

**Moving to a bigger or new VM.** The data is on the volume, not on the VM:
1. Run `docker compose stop` and then `sudo umount /srv/tram`.
2. Detach the volume in the web interface.
3. Attach it to the new VM.
4. Run `setup.sh` there with the volume's device name. The script finds the existing filesystem and reuses it without formatting.

Alternatively, **Resize Instance** changes the flavor of the existing VM in place.

**Growing the volume.**
1. Stop the services and unmount the volume, as above.
2. Detach the volume.
3. In the volume's menu, choose **Extend Volume**.
4. Re-attach it.
5. Run `setup.sh`, which mounts it.
6. Run `sudo resize2fs /dev/vdb`. ext4 can grow while it is mounted.

## Public HTTPS dashboard

The dashboard can be served at `https://<vm-hostname>`. cPouta gives every floating IP a DNS name of the form `fip-86-50-253-12.kaj.poutavm.fi`; find yours with `nslookup <floating-ip>`. The setup has these parts:
- **Firewall:** `WEB=1 bash deploy/cpouta/provision.sh <your-ip>/32` adds a `tram-web` security group that opens port 443 only. SSH stays limited to your IP.
- **Proxy:** `sudo bash deploy/cpouta/setup.sh --public <vm-hostname>` starts [Caddy](../Caddyfile). Caddy gets a Let's Encrypt certificate through port 443 itself and renews it automatically. Port 80 stays closed.
- **Protecting the collector:**
  - The dashboard container is capped at 1 GB of memory.
  - The collector is the last process the kernel would kill if memory runs out.
  - Page views never start a processing run (`TRAM_DASHBOARD_PROCESS_ON_DEMAND=false`).

## Automatic deploys

`tram-autodeploy.timer` runs [autodeploy.sh](autodeploy.sh) every 5 minutes:
1. It checks GitHub for a new commit on `main`.
2. When there is one, it asks the GitHub API whether every CI check on that commit passed.
3. Only then does it fast-forward the clone and run `docker compose up -d --build`.

A failing or unfinished CI run leaves the server on the previous commit. Nothing connects in to the VM, so no deploy keys or extra open ports are needed.

## Backups to CSC Allas

`tram-backup.timer` runs [backup.sh](backup.sh) every hour. It uses `rclone copy`, which never deletes anything, to copy `/srv/tram/data/raw` and `/srv/tram/models` to an Allas bucket. A file deleted or damaged on the VM therefore stays safe in Allas.

To turn backups on (once Allas is enabled for the project):

```bash
# setup.sh has already installed rclone, s3cmd, restic and the OpenStack client that allas_conf needs
git clone https://github.com/CSCfi/allas-cli-utils.git ~/allas-cli-utils
source ~/allas-cli-utils/allas_conf -u <csc-username> -p project_2022568  # asks for your CSC password
sudo bash deploy/cpouta/enable-backups.sh                              # bucket tram-mlops-2022568 by default
```

The S3 keys need your CSC password once: a cPouta application credential isn't allowed to create them (Keystone answers "403 Forbidden").

[enable-backups.sh](enable-backups.sh) does the following:
1. Copies the S3 keys that `allas_conf` saved in `~/.aws/credentials` into a root-only `/etc/tram/rclone.conf`, and makes `allas_conf`'s own key files private.
2. Writes `ALLAS_BUCKET` to `/etc/tram/backup.env`.
3. Creates the bucket.
4. Turns on the timer.
5. Runs the first backup.

Bucket names are visible to all Allas users and can't be renamed. The keys don't expire; revoke them with `source ~/allas-cli-utils/allas_conf --s3remove` if the VM is ever compromised.

To restore, run `rclone --config /etc/tram/rclone.conf copy allas:<bucket>/data/raw /srv/tram/data/raw`.

Until backups are enabled, the volume is the only copy of the data. Copy finished days to your laptop now and then (see the table above).

## Alerts

The hourly job ends by reporting to [Healthchecks.io](https://healthchecks.io), which emails you when:
- there is a new gap in the tram data, or nothing is arriving
- the hourly job failed for the second time within 24 hours
- no report has come for 1.5 hours, for example because the whole VM is down

To turn alerts on:
1. Sign up at healthchecks.io and add a check named `tram-hourly`. Use a **Simple** schedule with a period of **1 hour** and a grace time of **30 minutes**.
2. Copy the check's ping URL. Treat it like a password: anyone who has it can send false reports.
3. On the VM, run `nano ~/helsinki-tram-mlops/.env` and add this line with your URL: `HEALTHCHECKS_URL=https://hc-ping.com/...`
4. In `~/helsinki-tram-mlops`, send a test alert: `docker compose run --rm process python -m tram_mlops.watch --test`. An email should arrive within a few minutes, and another when the next hourly run reports that all is fine.

Healthchecks.io emails when the check goes down and when it recovers, not for every report. If problems follow each other hour after hour, you get one email, and the details of each are in the check's event list.

Without `HEALTHCHECKS_URL`, results only go to the job's log. To stop alerts, pause the check on the website.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `ssh` hangs, then "Connection timed out" | Your IP isn't in `tram-ssh`. Add a rule (step 3). |
| `Permission denied (publickey)` | Wrong key or user. The user must be `ubuntu` and the key `~/.ssh/cpouta`. |
| `permission denied ... docker.sock` | Log out and back in after the first setup. |
| `setup.sh` says nothing is mounted | Pass the device: `sudo bash deploy/cpouta/setup.sh /dev/vdb` |
| Dashboard says "No tram data" | Check `docker compose logs ingest`. The VM needs outbound access to `mqtt.hsl.fi:1883`, which cPouta allows by default. |
