"""Open and close the gripper through the Lab 5 /toggle_gripper service (std_srvs/Trigger).

That service only toggles, so this class remembers whether the gripper is open and only
toggles when needed. If it gets out of sync (e.g. someone toggled it by hand), set
``gripper_starts_open`` to match before starting pick_and_place, or toggle it by hand:

    ros2 service call /toggle_gripper std_srvs/srv/Trigger
"""
import time

from rclpy.callback_groups import ReentrantCallbackGroup
from std_srvs.srv import Trigger


class GripperController:

    def __init__(self, node, service='/toggle_gripper', starts_open=True, settle_sec=1.0,
                 dry_run=False):
        self.node = node
        self.log = node.get_logger()
        self.cli = node.create_client(Trigger, service, callback_group=ReentrantCallbackGroup())
        self.service = service
        self.is_open = starts_open
        self.settle_sec = settle_sec
        self.dry_run = dry_run

    def wait_until_ready(self, timeout=10.0):
        if self.dry_run:
            return True
        if not self.cli.wait_for_service(timeout_sec=timeout):
            self.log.error(f'{self.service} not available. Is the gripper node running?')
            return False
        return True

    def open(self):
        return True if self.is_open else self.toggle()

    def close(self):
        return self.toggle() if self.is_open else True

    def toggle(self):
        """Call the service (blocking; use from a worker thread). Returns True on success."""
        action = 'Closing' if self.is_open else 'Opening'
        if self.dry_run:
            self.log.info(f'[dry run] {action} gripper')
            self.is_open = not self.is_open
            return True
        self.log.info(f'{action} gripper')
        future = self.cli.call_async(Trigger.Request())
        deadline = time.time() + 5.0
        while not future.done() and time.time() < deadline:
            time.sleep(0.01)
        if not future.done() or future.result() is None:
            self.log.error('Gripper service call failed')
            return False
        result = future.result()
        if not result.success:
            self.log.error(f'Gripper refused: {result.message}')
            return False
        self.is_open = not self.is_open
        time.sleep(self.settle_sec)  # give the fingers time to move
        return True
