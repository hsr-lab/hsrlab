# Adding or characterising an HSR

HSRLab's robot profiles describe specific units. To bring another HSR (another HSR-B, an HSR-C, ...) into HSRLab:

1. **Identify the unit.** Record its robot version and the description it loads (for example `hsrb4s`, `hsrc1s`),
   and compare the description's joint names, ranges and offsets with HSR-B's (`source/hsrlab/hsrlab/robots/hsr_c.py`
   shows how this was done for HSR-C).
2. **Run the measurement protocol** ([`../hardware_measurement_protocol.md`](../hardware_measurement_protocol.md)):
   per-joint responses through the robot's own controller, with your own safety procedures and an operator at the
   run-stop. Write down the fit and held-out split **before** recording.
3. **Create a profile**: a new identity (never an edit of `physical-v1`, `physical-v1.1` or
   `hsrb-calibrated-arm-v1`), with a parameter card like
   [`configs/robot/hsrb_calibrated_arm_v1.yaml`](../../configs/robot/hsrb_calibrated_arm_v1.yaml) and a summary like
   [`release/profiles/hsr_b.yaml`](../../release/profiles/hsr_b.yaml).
4. **Validate it** on held-out trials the fit never saw, against a bar fixed in advance, and state the validity
   ranges and what is not calibrated.
5. **Run the reference tasks** (Reach, Grasp, PickPlace) under the new profile and report the full metric vector.
6. **Submit** the card, the evidence and the results (contact ranulfo@tohoku.ac.jp until the public repository opens).

**Tooling.** Today these steps use research scripts (`scripts/hardware/`, `hsrlab.calibration`), which are written
for the lab's robots and are not yet packaged for other users. A packaged measurement and fitting
workflow is **planned (future)**.
