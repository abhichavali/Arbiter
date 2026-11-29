"""Live demo + demo-video tooling (demo branch only; nothing here is an evaluation result).

- ``cove.demo.overview``  third-person overview camera added WITHOUT editing cove/envs (scene-cfg wrapper)
- ``cove.demo.goal``      free-text prompt -> goal over the scene's objects and the skill library (honest parse)
- ``cove.demo.engine``    one warm simulator; runs the unchanged closed loop (cove.eval.loop.run_batch) with a
                          stepping proxy for real-time pacing, live disturbance injection and status capture
- ``cove.demo.server``    stdlib HTTP server: MJPEG stream, prompt box, buttons, status panel
- ``cove.demo.clips``     demo mp4s (overview camera + overlays) from the same engine

Privileged simulator state never reaches the Arbiter or the planner: the loop's own guard
(``cove.eval.guard.assert_non_privileged``) stays on. Ground truth is only shown in the UI / videos and
is labelled "ground truth (not seen by the model)".
"""
