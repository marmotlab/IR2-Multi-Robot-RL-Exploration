"""Print the result line of the short demo."""
import sys

from score import judge

info, result = judge(sys.argv[1])
if result is None:
    print("[demo] RESULT: FAIL (episode skipped by IR2)")
    sys.exit(1)
success, steps, metres = result[:3]
print(f"[demo] {info['set']} map {info['map']}: {info['robots']} robots, {steps} steps, longest path {metres:.0f} m "
      f"(Table II means: 48.8 steps, 581 m)")
print(f"[demo] RESULT: {'PASS' if success else 'FAIL'}")
sys.exit(0 if success else 1)
