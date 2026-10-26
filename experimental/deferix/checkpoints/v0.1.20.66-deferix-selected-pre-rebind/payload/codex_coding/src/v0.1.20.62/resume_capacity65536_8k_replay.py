"""Resume only unfinished trials in a fresh directory without editing frozen evidence."""

import signal

import run_capacity65536_replay as driver

SOURCE = driver.BASE / "capacity65536_8k_leftsnap_20261014"
DESTINATION = driver.BASE / "capacity65536_8k_leftsnap_20261014_resume"


def main():
    config = driver.read(SOURCE / "configuration.json")
    driver.guard.replay.check_manifest(config["source_hashes"])
    status = driver.read(SOURCE / "status.json")
    complete = {(item["method"], item["repeat"]) for item in status["completed"]}
    assert complete == {("spc_state_only", 1), ("full_factor", 1)}
    config["order"] = [item for item in config["order"]
                       if (item["method"], item["repeat"]) not in complete]
    config["name"] = DESTINATION.name
    config["continuation_of"] = str(SOURCE)
    config["resume_runner_sha256"] = driver.sha(__import__("pathlib").Path(__file__))
    DESTINATION.mkdir(exist_ok=False)
    driver.save(DESTINATION / "configuration.json", config)
    driver.save(DESTINATION / "arrival_contract.json", driver.read(SOURCE / "arrival_contract.json"))
    driver.save(DESTINATION / "status.json", dict(status="prepared", completed=[]))
    driver.execute(DESTINATION, config)


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    main()
