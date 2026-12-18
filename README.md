# FunREC 

# Reconstructing Functional 3D Scenes from Egocentric Interaction Videos

<video src="https://raw.githubusercontent.com/functionalscenes/functionalscenes.github.io/refs/heads/main/static/videos/short_vid.mp4"
       controls muted loop playsinline width="100%">
  <a href="https://raw.githubusercontent.com/functionalscenes/functionalscenes.github.io/refs/heads/main/static/videos/short_vid.mp4">Watch the overview video</a>
</video>

FunREC takes a single egocentric RGB-D interaction video and reconstructs a functional 3D
digital twin of the environment. The system automatically identifies articulated scene
components, estimates their kinematic parameters along with per-timestep poses, and jointly
reconstructs the static scene and each movable part, including interiors. The final output is
a 3D scene reconstruction with fully interactable articulated elements.



## 📚 Documentation

- **[INSTALL.md](INSTALL.md)** — environment, dependencies, model checkpoints, API keys
- **[docs/USAGE.md](docs/USAGE.md)** — running the pipeline, selecting steps, custom recordings
- **[docs/CONFIGURATION.md](docs/CONFIGURATION.md)** — every setting of the configs, and scene mode
- **[docs/DATA.md](docs/DATA.md)** — the datasets and the on-disk data format
- **[docs/EVALUATION.md](docs/EVALUATION.md)** — metrics, coverage, and scoring another method
- **[docs/VISUALIZATION.md](docs/VISUALIZATION.md)** — the viewers for cameras, 4D scenes and tracks
- **[docs/TOOLKIT.md](docs/TOOLKIT.md)** — using the dataset devkit on its own

## Repository layout

```
funrec/      the pipeline: the reconstruction system, shared utils, Ceres bindings
toolkit/     dataset devkit: loader, evaluation, viewers (usable without funrec)
scripts/     run_system.py (one interaction), run_scene.py (scene mode)
configs/     one YAML per dataset
docs/        usage, configuration, data format, evaluation, visualization
```

<!-- License -->
## ⚖️ License

FunREC's code and datasets are licensed under the [MIT License](LICENSE).

The following dependencies are released under different licenses: [SAM](https://github.com/facebookresearch/segment-anything/blob/main/LICENSE) (Apache License 2.0), [SAM3](https://github.com/facebookresearch/sam3/blob/main/LICENSE) (SAM License), [TAPIP3D](https://github.com/zbw001/TAPIP3D/blob/main/LICENSE) (Apache License 2.0), and [Ceres Solver](https://github.com/ceres-solver/ceres-solver/blob/master/LICENSE) (BSD 3-Clause License).

## 🙏 Acknowledgments

We thank the following projects for their wonderful contributions:

[Azure Kinect SDK](https://github.com/microsoft/Azure-Kinect-Sensor-SDK),
[BundleSDF](https://bundlesdf.github.io/),
[Ceres Solver](https://github.com/ceres-solver/ceres-solver),
[HOI4D](https://hoi4d.github.io/),
[Isaac Sim](https://developer.nvidia.com/isaac/sim),
[MonST3R](https://monst3r-project.github.io/),
[OmniGibson](https://github.com/StanfordVL/OmniGibson),
[Open3D](https://www.open3d.org/),
[RoMaV2](https://github.com/Parskatt/RoMaV2),
[SAM](https://github.com/facebookresearch/segment-anything),
[SAM2](https://github.com/facebookresearch/sam2),
[SAM3](https://github.com/facebookresearch/sam3),
[SupeRansac](https://github.com/danini/superansac),
[TAPIP3D](https://github.com/zbw001/TAPIP3D),
[Viser](https://github.com/viser-project/viser)


<!-- Citation -->
## 📜 Citation

If you find this work helpful, please consider citing our paper:

```bibtex
@inproceedings{delitzas2026funrec,
  title={{Reconstructing Functional 3D Scenes from Egocentric Interaction Videos}},
  author={Delitzas, Alexandros and Zhang, Chenyangguang and Gavryushin, Alexey and Di Mario, Tommaso and Sun, Boyang and Dabral, Rishabh and Guibas, Leonidas and Theobalt, Christian and Pollefeys, Marc and Engelmann, Francis and Barath, Daniel},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

<!-- Contact -->
## 📧 Contact

For any enquiries, please contact [Alex](mailto:alexandros.delitzas@inf.ethz.ch) (alexandros.delitzas@inf.ethz.ch).
