# AWS settings (optional)

Settings used to run the full-size experiments on one cloud GPU machine (an NVIDIA L4). Nothing here is needed to run the code locally.

| File | Purpose |
|---|---|
| [`block-device.json`](block-device.json) | A 200 GB encrypted root disk, deleted with the machine. The `rel-event` graph cache and outputs need the space. |
| [`ec2-trust.json`](ec2-trust.json) | Lets an EC2 machine assume the role that carries the storage policy below. |
| [`wtl-s3-policy.json`](wtl-s3-policy.json) | Read and write access to one storage bucket for outputs. Replace `<ACCOUNT>` with your own account ID. |
| [`budget.json`](budget.json) | A monthly cost budget, so spending alerts arrive before costs grow. |
