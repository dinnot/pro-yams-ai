# OCI Ampere A1 — always-on real-DP AI pool

Standing up the full 3.4 GB dense DP tables on an Oracle Cloud **Always Free**
instance, registered alongside the existing fleet.

Why this is worth doing: today the only `dpMode: real` instances are on the home
GPU box, reached through `serve-and-register.sh`. When that box is off, every
game falls back to the VPS's distilled containers at **~4.6 s (1v1) / ~9.2 s
(2v2)** per call. An OCI A1 instance has 12 GB of Always Free RAM against a
measured ~5.3 GiB for both pools in real mode (§0) — enough to hold the dense
table resident permanently, so real mode can be up 24/7 at no cost.

[`DEPLOYMENT.md`](DEPLOYMENT.md) is the general design; [`VPS-RUNBOOK.md`](VPS-RUNBOOK.md)
is the live OVH fleet. This file is the OCI box only.

---

## 0. The one thing that makes this different: it's ARM

Always Free gives you a choice of two shapes, and only one can do this:

| Shape | Always Free allowance | Verdict |
|---|---|---|
| `VM.Standard.A1.Flex` (Ampere, **aarch64**) | **2 OCPU + 12 GB RAM** total | **The only option.** Real mode needs ~3.4 GB resident. |
| `VM.Standard.E2.1.Micro` (AMD, x86-64) | 2 instances, 1 OCPU + **1 GB** each | Cannot hold the table. Distilled only — no better than the VPS. |

> **The A1 allowance was halved on 2026-06-15** — from 4 OCPU / 24 GB (3,000
> OCPU-hours + 18,000 GB-hours per month) to **2 OCPU / 12 GB** (1,500 + 9,000),
> with no announcement. Oracle's docs now read: *"All tenancies get the first
> 1,500 OCPU hours and 9,000 GB hours per month for free … For Always Free
> tenancies, this is equivalent to 2 OCPUs and 12 GB of memory."* Third-party
> reporting says enforcement (auto-shutdown of over-entitlement instances)
> begins **2026-08-18**; that date is *not* in Oracle's documentation, so treat
> it as unconfirmed. Provisioning at 2/12 from the start sidesteps the question
> entirely — do not create a 4/24 instance expecting to keep it.

### Does it still fit in 12 GB? Yes — measured, not estimated

Taken from `/proc/<pid>/smaps_rollup` on the two live real-DP pools:

| | 1v1 | 2v2 |
|---|---|---|
| `Shared_Clean` (the mmap'd `dp_v1.bin`) | 3,507,340 kB | 3,507,352 kB |
| `Private_Dirty` + `Private_Clean` | 1,142,828 kB | 891,420 kB |
| `Pss` | 2,893,138 kB | 2,641,729 kB |

**Both pools together: ΣPss ≈ 5.28 GiB**, leaving ~6.5 GiB headroom in 12 GB.
Two things that measurement settles:

- The identical ~3.34 GiB `Shared_Clean` in both processes confirms the
  `MAP_SHARED` table is backed by **one** set of physical pages. It does not
  scale with pool count.
- The **~1 GiB of `Private_Dirty` per process does** — that's the non-DP
  precomputed tables, heap-allocated per process and not shared. Budget ~1 GiB
  for every additional pool you add; the table itself is free after the first.

That reading is from the local **CUDA** build, which additionally maps
`libtorch_cuda`/`cublas`/`cudnn`. The CPU-only ARM build has no CUDA libraries
to map, so expect it at or below these figures — the 12 GB box is not tight.

So the deploy image has to be built for `linux/arm64`. Two things in this repo
were x86-only; both are now fixed, and nothing else in the tree is
architecture-specific (there are no x86 intrinsics anywhere in `src/`):

1. **`CMakeLists.txt`** — `DEPLOY_PORTABLE=ON` emitted `-march=x86-64-v3`, which
   aarch64 gcc rejects outright. It now picks per-architecture:
   `x86-64-v3` on x86_64, `armv8.2-a` on aarch64 (covers Neoverse N1/N2,
   Ampere Altra, Graviton2+).
2. **`deploy/Dockerfile`** — PyTorch publishes **no Linux aarch64 libtorch zip**
   (the only ARM zips on `download.pytorch.org/libtorch/cpu/` are macOS). The
   builder stage now unpacks the `manylinux_2_28_aarch64` **wheel** into the
   same `{lib,include,share}` layout `find_package(Torch)` expects, when
   `TARGETARCH=arm64`. Two properties of that wheel were verified before
   committing to this path:
   - `TorchConfig.cmake` sets `-D_GLIBCXX_USE_CXX11_ABI=1`, matching the
     apt-installed gRPC/protobuf/absl. An ABI=0 wheel would have failed to link
     against them and forced a from-source gRPC build.
   - `libtorch_cpu.so` carries `DT_RPATH [$ORIGIN:$ORIGIN/../../torch.libs]` and
     needs the auditwheel-vendored `libopenblasp` / `libarm_compute` / `libgomp`
     from the sibling `torch.libs/`. The Dockerfile flattens those into `lib/`,
     so `$ORIGIN` resolves them — which matters because **`DT_RPATH` is searched
     before `LD_LIBRARY_PATH`**, so the runtime stage's flat `/app/lib` copy and
     the entrypoint's `LD_LIBRARY_PATH` keep working unchanged on both arches.

**Build on the OCI box itself.** Cross-building arm64 under qemu on the x86
machine works but is roughly an order of magnitude slower for a tree this size;
2 Ampere cores compile it natively without complaint — slowly, but once.

---

## 1. Provision the instance

### 1.1 Before you click anything

**Check the region selector in the top-right bar.** Always Free resources exist
only in your tenancy's **home region** — Oracle's docs: *"All Oracle Cloud
Infrastructure accounts (whether free or paid) have a set of resources that are
free of charge in the home region of the tenancy, for the life of the account."*
Build this in any other region and you get billed at normal rates. The home
region is fixed at signup and cannot be changed, so if the selector shows
something else, switch it back before creating anything.

Have your SSH public key ready (`cat ~/.ssh/id_ed25519.pub`). There is no
password login on OCI images — miss this step and you cannot get in, short of
rebuilding the instance.

### 1.2 The Create-instance flow

Console → hamburger menu (☰) → **Compute → Instances → Create instance**.

1. **Name** — e.g. `yams-ai-oci`. **Compartment**: root is fine.

2. **Placement → Availability domain.** In a multi-AD region you'll see AD-1 /
   AD-2 / AD-3.

   **This choice gates the shape list downstream.** The Browse-all-shapes panel
   only offers what the selected AD can currently host, so if A1 is unavailable
   in the AD you're on, the shape simply won't be selectable and you'll be stuck
   on the `E2.1.Micro` default with no obvious explanation — the console does not
   tell you the AD is the reason. *Confirmed in practice on this deployment:
   AD-1 would not allow the shape change; **switching to AD-2 made it
   selectable**.*

   So if step 4 won't let you change shape, come back here and cycle the AD
   before assuming anything else is wrong. Leave the rest of Placement alone.

3. **Security** — leave Shielded Instance and Confidential Computing **off**.
   Neither is supported on A1 in the free tier and enabling them narrows your
   capacity options.

4. **Image and shape.** The form defaults to `VM.Standard.E2.1.Micro` (the x86
   micro shape), which cannot run this. *Change the shape first* — the image
   list filters by architecture, so doing shape before image prevents landing on
   an x86 image.

   The exact path, per Oracle's docs: in the **Basic information** section find
   the **Image and shape** block and select **Change shape**. That opens the
   **Browse all shapes** panel:
   - **Instance type** → **Virtual machine**.
   - **Shape series** → **Ampere**. The panel may open on a different processor
     group (AMD), which lists only E2/E3/E4/E5 shapes — `VM.Standard.A1.Flex`
     won't appear until you switch series. Oracle's docs: *"The
     `VM.Standard.A1.Flex` shape is an Always Free shape."*

     **If Ampere is missing or the shape won't select, go back to step 2 and
     change the availability domain.** Shape availability is per-AD, and this is
     by far the most common cause — it is what happened here (AD-1 no, AD-2
     yes). Cycle every AD before investigating anything else.
   - Select `VM.Standard.A1.Flex`, then confirm with **Select shape**.
   - Set **OCPUs = 2**. The memory field usually auto-fills to **12 GB**
     (6 GB/OCPU); if it doesn't, set it to 12 manually.
   - **Look for the green "Always Free-eligible" chip.** This is your
     confirmation. If it disappears when you nudge a slider, you have exceeded
     the entitlement — back off until it returns. Do not create an instance
     without it.
   - Now **Change image** → **Canonical Ubuntu** → **24.04**. The build name
     will contain `aarch64` (e.g. `Canonical-Ubuntu-24.04-aarch64-...`). If you
     only see x86 builds, the shape didn't take — redo this step.

   **If you've tried every AD and Ampere is still absent or greyed out**, then
   check your tenancy's A1 core limit:
   **Governance & Administration → Limits, Quotas and Usage** → service
   **Compute** → look for *"Cores for Ampere A1 based VM and BM instances"*
   (`standard-a1-core-count`), checking each availability domain. A limit of
   **0** means the shape genuinely isn't available to you — common on tenancies
   whose 30-day trial has expired without upgrading to Pay As You Go. The fix is
   to upgrade to PAYG (which also helps with §1.3); a service-limit increase
   request is free to file but rarely granted for free-tier A1.

   > **Don't plan to "fix it later" by resizing.** OCI cannot change an
   > instance's shape across architectures — an x86 `E2.1.Micro` cannot become
   > an Arm `A1.Flex`. If you already created a micro instance intending to
   > convert it, terminate it and create a new one.

5. **Networking. Build the VCN *before* the instance — not inline.**

   The instance form's **Create new virtual cloud network** option looks like the
   obvious choice, but it leaves **"Automatically assign public IPv4 address"
   greyed out**, with the warning *"You must select a public subnet to assign a
   public IPv4 address."* The subnet doesn't exist yet at that point, so the form
   can't confirm it's public and refuses to enable the toggle. The same page
   carries Oracle's own hint: *"There are additional options available when you
   use the Networking pages in the console. To have the full range of options,
   Create a VCN and Create a Subnet and then select an existing VCN and subnet
   when you create a compute instance."*

   So, in a separate tab first: **Networking → Virtual cloud networks → Start
   VCN Wizard → "Create VCN with Internet Connectivity"**. Give it a name, accept
   the default CIDRs (VCN `10.0.0.0/16`, public subnet `10.0.0.0/24`, private
   `10.0.1.0/24`), and create. That provisions the internet gateway, NAT gateway,
   route tables and both subnets in one shot.

   Then back in the instance form: **Select existing virtual cloud network** →
   pick that VCN → pick the **public** subnet. The public-IP toggle becomes
   enabled; switch it **on**.

   **A public IP is genuinely required here**, not just a convenience — the box
   needs outbound internet for `apt`, `git`, the Docker build's downloads, *and*
   the outbound SSH tunnel to `ovhvps` (§6), plus inbound SSH for you to
   administer it. (Outbound alone could be served by the private subnet's NAT
   gateway, but then you'd need a bastion to reach the box at all — not worth it
   for a single host.)

   **You still do not need to open any ingress ports.** The pools never accept
   inbound connections; they only dial *out*. The wizard's default public-subnet
   security list allows SSH on 22 and nothing else, which is exactly right —
   leave it alone.

6. **Add SSH keys** → **Paste public keys** → paste your `.pub` contents.

7. **Boot volume** → tick **Specify a custom boot volume size** → **100 GB**
   (default is ~47 GB). Always Free covers 200 GB of block storage total, so
   this is free. **Leave the boot volume performance / VPU setting at its
   default** — raising it above the default is a billable change.

8. **Create.** Wait for the state to go orange PROVISIONING → green RUNNING,
   then copy the **Public IP address** from the instance details page.

```bash
ssh ubuntu@<PUBLIC_IP>        # Ubuntu images use the 'ubuntu' user
```

### 1.3 The capacity wall

`Out of host capacity` on A1 is the normal experience, not a misconfiguration.
Note that **region-hopping is not a workaround here** — leaving the home region
forfeits Always Free. What does work, in order:

1. **Change availability domain and retry.** Oracle's docs confirm A1 instances
   can be created in *any* AD (except South Korea North/Chuncheon), so cycle
   AD-1 → AD-2 → AD-3. This is the highest-yield move.
2. **Retry on a loop.** Capacity is released continuously; people routinely get
   in after hours or days of retrying. Once the form is filled in, the console's
   error leaves your inputs intact — just resubmit. If you'd rather not babysit
   it, script the retry with the OCI CLI (§1.4).
3. **Upgrade to Pay As You Go.** PAYG tenancies get priority for A1 capacity and
   are not subject to idle reclamation (§8); the free allowance still applies,
   so the box stays free. Caveat: on the *new* 2/12 limit Oracle's docs say
   "**all** tenancies," while some support replies have claimed PAYG keeps 4/24.
   That distinction has never appeared in published policy — don't build on it.
   Upgrade for capacity and reclamation, not for extra cores.

### 1.4 Optional: retry from the CLI instead of the console

Worth it only if you're getting capacity errors and don't want to keep clicking.
Create the instance once in the console to get the flow right; when it fails,
the console still shows you the exact OCIDs it would have used. Then:

```bash
# In Cloud Shell (top-right >_ icon) the CLI is pre-authenticated.
oci compute instance launch \
    --compartment-id <COMPARTMENT_OCID> \
    --availability-domain <AD_NAME> \
    --shape VM.Standard.A1.Flex \
    --shape-config '{"ocpus":2,"memoryInGBs":12}' \
    --image-id <UBUNTU_AARCH64_IMAGE_OCID> \
    --subnet-id <SUBNET_OCID> \
    --boot-volume-size-in-gbs 100 \
    --assign-public-ip true \
    --metadata '{"ssh_authorized_keys":"ssh-ed25519 AAAA... you@host"}'
```

Wrap it in a retry loop, alternating ADs:

```bash
until oci compute instance launch ... ; do sleep 60; done
```

Find the current Ubuntu aarch64 image OCID with:

```bash
oci compute image list --compartment-id <TENANCY_OCID> \
    --operating-system "Canonical Ubuntu" --operating-system-version "24.04" \
    --shape VM.Standard.A1.Flex --query 'data[0].{name:"display-name",id:id}'
```

> The console's layout and field labels shift between OCI releases. The
> invariants that actually matter — home region, `VM.Standard.A1.Flex` at 2
> OCPU / 12 GB, an `aarch64` image, the Always Free-eligible chip, a public IP,
> and your SSH key — are stable even when the wizard is rearranged.

---

## 2. Host prep

**An init script is optional.** The create-instance form has an
**Advanced options → Management → Initialization script** field that takes
cloud-init user-data. [`oci/cloud-init.yaml`](oci/cloud-init.yaml) does exactly
what this section does by hand — paste it there and skip to §3, or ignore it and
run the commands below. Same result either way.

The one thing it buys you: the `docker` group is applied before your first
login, so you skip the usual log-out/log-in cycle. What it deliberately does
*not* do is clone the repo, build the image, or fetch `dp_v1.bin` — those need
the gitignored `deploy/assets/` staged from the `pro-yams` checkout, which does
not exist at first boot. §§3–5 stay manual regardless.

If you use it, check it actually finished before carrying on — a failed
cloud-init run is silent unless you look:

```bash
cloud-init status --wait          # expect: status: done
sudo tail -50 /var/log/cloud-init-output.log
```

Otherwise, by hand:

```bash
ssh ubuntu@<OCI_IP>

sudo apt-get update && sudo apt-get install -y ca-certificates curl git rsync
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"      # log out and back in
sudo systemctl enable docker

sudo mkdir -p /opt/yams-ai && sudo chown "$USER": /opt/yams-ai
```

**Check the root filesystem actually grew into the 100 GB boot volume.** A
custom-sized boot volume does not always mean a resized root partition — you can
end up with a 100 GB volume and a ~45 GB filesystem, which then runs out
mid-build with a confusing error:

```bash
df -h /                              # want ~97G, not ~45G
# If it's short:
sudo growpart /dev/sda 1 && sudo resize2fs /dev/sda1
```

> **Ubuntu images on OCI ship a restrictive `iptables` ruleset** that drops most
> inbound traffic regardless of what the console security list says. It has
> bitten many people — but it is irrelevant here, because nothing dials in.
> Don't "fix" it; leaving it closed is the point.

---

## 3. Ship the code and the baked assets

The repo is on GitHub, but `deploy/assets/` is gitignored (it's staged from the
sibling `pro-yams` checkout), so it travels separately.

```bash
# On the OCI box:
git clone https://github.com/dinnot/pro-yams-ai.git ~/pro_yams_ai
cd ~/pro_yams_ai && git checkout <the branch carrying the ARM fixes>

# From your build machine — stage, then push the ~44 MB of baked assets:
deploy/stage-assets.sh
rsync -avz deploy/assets/ ubuntu@<OCI_IP>:~/pro_yams_ai/deploy/assets/
```

Same warning as the VPS runbook §3.1: `stage-assets.sh` picks up whatever models
are currently in `pro-yams`. Diff before shipping if you didn't mean to change
the model:

```bash
md5sum deploy/assets/weights/*/best.model /home/sorin/pro-yams/models/weights/*/best.model
```

---

## 4. Build the arm64 image

**Pre-flight first (30 seconds, saves a 20-minute failed build).** The runtime
stage pins exact Ubuntu 26.04 SONAME packages — `libgrpc++1.51t64`,
`libprotobuf32t64`, `libabsl20260107`. Ubuntu builds these from the same source
across architectures so the names should be identical on arm64, but that is the
one thing in this plan I could not verify from an x86 machine. Check it on the
box before building:

```bash
docker run --rm ubuntu:26.04 sh -c 'apt-get update -qq && \
  apt-get install -y --no-install-recommends --dry-run \
  libgrpc++1.51t64 libprotobuf32t64 libabsl20260107 libgomp1 libstdc++6 >/dev/null \
  && echo "runtime deps OK"'
```

If a name has drifted on arm64, adjust the runtime stage's list to match — the
Dockerfile's existing comment already anticipates this ("If a name drifts, apt
fails loudly here").

```bash
cd ~/pro_yams_ai
docker build -f deploy/Dockerfile -t yams-ai:cpu .
```

Docker sets `TARGETARCH=arm64` automatically on this host, so the wheel branch
of the libtorch step fires with no extra flags. Expect a long first build — it
downloads a ~95 MB wheel and compiles the tree on 2 cores. Confirm it landed:

```bash
docker run --rm --entrypoint sh yams-ai:cpu -c 'file /app/ai_server | cut -c1-120'
# ...ELF 64-bit LSB pie executable, ARM aarch64...
```

---

## 5. Get `dp_v1.bin` onto the box — pick one

**Option A — generate it in place (no 3.4 GB upload).** `init_dp_tables()`
builds the tables and saves them whenever the cache file is absent, and real
mode routes the path straight there. So mount the *directory* writable once and
let the server build it:

Note `DP_MODE` must be set explicitly — the entrypoint defaults to `distilled`,
which never touches the dense table and so would generate nothing. Mount the
**directory** read-write (the steady-state compose mounts the file read-only):

```bash
docker run --rm --name dpgen \
    -e VARIANT=1v1 -e DP_MODE=real -e DP_REAL_CACHE=/data/dp_v1.bin \
    -v /opt/yams-ai:/data \
    yams-ai:cpu

# In another shell: it's written during startup, before the server serves.
watch -n5 ls -lh /opt/yams-ai/dp_v1.bin     # ~3.4 GB when complete
docker stop dpgen                            # then stop the generator
```

Caveat worth knowing: floating-point results can differ in the last bits between
x86 and ARM (FMA contraction, different libm), so an ARM-generated table is not
guaranteed byte-identical to the one the GPU box uses. It is a valid table
either way; it just means a rare near-tie could resolve differently between the
two real pools.

**Option B — upload the exact file you already have.** Removes that caveat
entirely, at the cost of a 3.4 GB upload bounded by your home upstream. OCI
charges nothing for ingress.

```bash
rsync -avP --compress cache/dp_tables/dp_v1.bin ubuntu@<OCI_IP>:/opt/yams-ai/dp_v1.bin
```

Take Option B if you want the two real pools to be decision-identical; Option A
if the upload is painful.

---

## 6. The tunnel

Exactly the GPU box's topology, on ports that don't collide with it.

**On the OCI box** — make a key and hand it to the VPS:

```bash
ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub          # copy this
cat >> ~/.ssh/config <<'EOF'
Host ovhvps
    HostName <VPS_IP>
    User debian
    IdentityFile ~/.ssh/id_ed25519
EOF
```

**On the VPS** — authorize it, ideally restricted to just this job:

```bash
# ~/.ssh/authorized_keys on ovhvps, one line:
# restrict,port-forwarding,permitopen="127.0.0.1:18300" ssh-ed25519 AAAA... oci-yams
```

`restrict` disables shells/PTY/agent forwarding while `port-forwarding` re-enables
just the forwards, so a compromise of the OCI box yields a tunnel and nothing
else. (`permitopen` constrains the `-L` forward; reverse forwards are governed by
the VPS's `AllowTcpForwarding`, already on for the GPU box.)

**Then install the unit:**

```bash
# On OCI, from the repo:
sudo cp deploy/oci/yams-tunnel.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now yams-tunnel
systemctl status yams-tunnel
```

Verify from the VPS that both reverse ports are now bound:

```bash
ssh ovhvps 'ss -tln | grep -E ":6005[34]"'
```

---

## 7. Start the pools and verify

```bash
cd ~/pro_yams_ai
docker compose -f deploy/docker-compose.oci.yml up -d
```

Then walk the same checks as the VPS runbook §4:

```bash
# Both pools listening on the OCI host (network_mode: host, so no docker-proxy).
ss -tln | grep -E ":5005[12]"

# Registered with the backend as dpMode=real.
curl -s https://proyams.com/v1/ai/pools | python3 -m json.tool
#   expect oci-1v1 / oci-2v2 at 127.0.0.1:60053 / :60054 alongside gpu-1v1 / gpu-2v2

# Registry persisted to Atlas (read the URI from ~/proyams.env — the VPS's local
# mongod is a different app's database and will look misleadingly empty).
ssh ovhvps 'URI=$(grep -h "^MONGODB_URI=" ~/proyams.env | head -1 | cut -d= -f2-); \
  mongosh --quiet "$URI" --eval "db.aiInstances.find({},{_id:0}).forEach(printjson)"'
```

**Don't judge health from `docker logs`.** As documented in the VPS runbook,
`ai_server`'s `std::cout` is block-buffered off a TTY, so the listen address and
heartbeat lines never appear. Use `ss` and `docker stats`. Heartbeat *failures*
do surface — those go to unbuffered `std::cerr`.

**Measure the latency before trusting it.** Real-DP-on-CPU was benchmarked at
888 µs/turn on x86; Ampere cores are decent but that number has not been
reproduced on ARM. Forward the ports and time a real call the same way §4 of the
VPS runbook does, and compare against the 20 s `AI_CLIENT_TIMEOUT_MS`.

---

## 8. Gotchas specific to this box

**Idle-instance reclamation.** Oracle reclaims Always Free compute that looks
idle — ~7 days where CPU, network *and* memory utilization all sit low (memory
applies to A1 shapes). A pool serving occasional games is exactly that profile.
The halved allowance helps here by accident: ~5.3 GiB against **12 GB** is ~44%
memory utilization, comfortably above the threshold, where the old 24 GB shape
would have sat at ~22%. So on 2/12 the memory criterion should not be met and
the instance should not qualify. If you want it off the table entirely, upgrade
to Pay As You Go — reclamation targets Always Free tenancies, and it also solves
§1's capacity problem.

**The table is shared, not doubled.** Both pools mmap the same file `MAP_SHARED`
read-only, so the kernel backs them with one set of physical pages: ~3.34 GiB
total, not 6.7 — verified via `Shared_Clean` in `smaps_rollup` (§0). `docker
stats` will still attribute it to both containers; that's double-counting shared
pages, not a leak. `free -m` and ΣPss are the honest numbers.

**Per-pool cost is ~1 GiB, and that part does scale.** The non-DP precomputed
tables are heap-allocated per process. Two pools fit 12 GB easily; if you ever
add more variants on the same box, budget ~1 GiB each.

**Two cores means a slow build.** With `nproc == 2` the Dockerfile's
`-j"$(nproc)"` compiles the tree two TUs at a time; libtorch-heavy translation
units want ~2 GB each, so peak build memory is ~4-5 GB — fine in 12 GB, but
expect the image build to take a while. It's a one-time cost.

**First start is slow, on purpose.** The loader maps with `MAP_POPULATE`, which
pre-faults all 3.4 GB rather than demand-paging it. On a fresh boot that's a
real read off the boot volume before the server accepts its first call; once
warm it's page-cache-resident. If you restart both pools, the second one gets it
free from the page cache.

**`-march=armv8.2-a`, not `native`.** The image is built with the portable ARM
baseline, so it will also run on Graviton or any other Neoverse box if you ever
move it. If you rebuild without `DEPLOY_PORTABLE=ON` you'll get `-march=native`
and an image pinned to Ampere.

**Two real pools now exist.** The backend prefers `dpMode: real`, and both the
GPU box and OCI advertise it — so traffic will spread across them, and games may
land on either. If you want the GPU box to stop taking traffic, stop
`serve-and-register.sh` and let its registration go stale.

**The distilled VPS pools stay as the last-resort fallback.** Don't remove them;
they're what catches a simultaneous OCI + GPU-box outage.
