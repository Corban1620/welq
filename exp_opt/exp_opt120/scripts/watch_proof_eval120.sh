#!/bin/bash
cd /run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3
LOG=exp_opt/exp_opt120/work/proof120.log
while ! grep -q '^RC=' "$LOG"; do
  sleep 15
done
if grep -q '^RC=0' "$LOG"; then
  echo "PROOF_OK $(date)"
  bash exp_opt/exp_opt120/scripts/run_proof_eval120.sh > exp_opt/exp_opt120/work/proof_eval120_driver.log 2>&1
  echo "PROOF_EVAL_RC=$? $(date)" >> exp_opt/exp_opt120/work/proof_eval120_driver.log
else
  echo "PROOF_FAILED $(date)" > exp_opt/exp_opt120/work/proof_eval120_driver.log
  tail -30 "$LOG" >> exp_opt/exp_opt120/work/proof_eval120_driver.log
fi
