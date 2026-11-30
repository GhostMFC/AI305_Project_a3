"""Launch the A3 keyboard/mouse data collection window."""

if __name__ == "__main__":
    import os

    # The UI and MuJoCo's offscreen renderer share the GLFW backend in this process.
    os.environ["MUJOCO_GL"] = "glfw"
    os.environ.pop("PYOPENGL_PLATFORM", None)

    from a3_dual_arm_sim.workflows.teleop_window import main

    main()
