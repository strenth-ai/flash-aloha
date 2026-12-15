# Chotu learnings

- 2026-12-15 | project: /home/thor/flash-aloha | Mistake: Camera recorder shutdown waited forever after a completed rollout. Correction: Bound recorder shutdown, unblock capture, and finalize the video before returning to the strategy menu.
- 2026-12-15 | project: /home/thor/flash-aloha | Mistake: OpenCV recording still hung because its GUI ran in a background thread, and failed rollouts could retain video. Correction: Run the camera GUI in a spawned process and discard video and labels after any unclean rollout or recorder failure.
