"""Write one Kubernetes Job per (dataset, seed, setting) for the NRP cluster into nrp/jobs/.
Code is mounted from the ConfigMap ece285-code, results go to the PVC ece285-tab under /work/ece285/results6.
Usage: python nrp/gen_jobs.py [smoke]
"""
import os, sys
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
os.makedirs("nrp/jobs", exist_ok=True)
TPL = """apiVersion: batch/v1
kind: Job
metadata:
  name: {name}
  labels: {{app: ece285-tab}}
spec:
  backoffLimit: 3
  ttlSecondsAfterFinished: 172800
  template:
    metadata:
      labels: {{app: ece285-tab}}
    spec:
      restartPolicy: OnFailure
      containers:
      - name: main
        image: pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime
        command: ["bash", "-c"]
        args:
        - |
          set -o pipefail
          pip install -q scikit-learn pandas scipy && mkdir -p /work/ece285/logs && cd /work/ece285 && cp /code/*.py . &&
          python experiment6.py {args} 2>&1 | grep -v Warning | tee -a logs/{name}.txt
        resources:
          requests: {{cpu: "4", memory: 8Gi, nvidia.com/gpu: 1, ephemeral-storage: 10Gi}}
          limits: {{cpu: "4", memory: 8Gi, nvidia.com/gpu: 1, ephemeral-storage: 10Gi}}
        volumeMounts:
        - {{name: code, mountPath: /code}}
        - {{name: work, mountPath: /work}}
      volumes:
      - name: code
        configMap: {{name: ece285-code}}
      - name: work
        persistentVolumeClaim: {{claimName: ece285-tab}}
"""
jobs = []
if SMOKE:
    jobs.append(("ece285-smoke", "adult 0 1000 200 full"))
else:
    for ds in ("adult", "default"):
        for s in (0, 1, 2): jobs.append((f"ece285-{ds}-full-s{s}", f"{ds} {s} 2000 15000 full"))
        for s in (0, 1):
            for n, k in ((1000, 15000), (4000, 15000), (2000, 30000)): jobs.append((f"ece285-{ds}-n{n}-k{k}-s{s}", f"{ds} {s} {n} {k} robust"))
for name, args in jobs:
    open(f"nrp/jobs/{name}.yaml", "w", newline="\n").write(TPL.format(name=name, args=args))
print(len(jobs), "jobs written to nrp/jobs/")
