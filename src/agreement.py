import hydra
from omegaconf import DictConfig

from src.agreements import agreement_table


@hydra.main(version_base=None, config_path="../conf", config_name="conf")
def main(full_cfg: DictConfig):
    agreement_table.compute_agreement(full_cfg)


if __name__ == "__main__":
    main()
