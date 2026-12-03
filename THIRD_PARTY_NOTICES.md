# Third-party software

The GraSLA policy is released under Apache License 2.0. The following projects retain their own terms.

- Utonia provides the point transformer. The included source carries its [Apache 2.0 license](third_party/Utonia/LICENSE). [Pointcept/Utonia](https://github.com/Pointcept/Utonia)
- GSNet provides frozen grasp proposals and crop features. The compatible source in `third_party/GSNet` retains the upstream restrictions on noncommercial academic or nonprofit research and redistribution. GraSLA wheels exclude this directory. [License](third_party/GSNet/LICENSE) · [Upstream](https://github.com/graspnet/graspness_unofficial)
- Portions of the multimodal fusion and training utilities are adapted from TurboVLA and GroundingDINO under the Apache 2.0 License. [License](licenses/TurboVLA-Apache-2.0.txt) · [TurboVLA](https://github.com/H-EmbodVis/TurboVLA) · [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- MinkowskiEngine and graspnetAPI are MIT-licensed dependencies. The compatibility patches target the commits in the [installation script](setup/install_third_party.sh).
- LIBERO and its two extensions supply the task descriptions, environments and assets. Install them under the terms of their respective repositories. Model weights and datasets retain their original terms.
