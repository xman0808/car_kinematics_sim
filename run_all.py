import run_step1_kinematics
import run_step2_pid
import run_step3_pure_pursuit
import run_step4_planning_tracking


def main() -> None:
    run_step1_kinematics.main()
    run_step2_pid.main()
    run_step3_pure_pursuit.main()
    run_step4_planning_tracking.main()


if __name__ == "__main__":
    main()
