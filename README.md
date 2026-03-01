# Naming to Learn: Class Incremental Learning for Vision-Language Model with Unlabeled Data
<p align="center">
<a href="https://github.com/zhoujiahuan1991/ICLR2026-N2L"><img src="https://hitscounter.dev/api/hit?url=https%3A%2F%2Fgithub.com%2Fzhoujiahuan1991%2FICLR2026-N2L&label=&icon=github&color=%23198754&message=&style=flat&tz=UTC"></a>
</p>

Official implementation of [Naming to Learn: Class Incremental Learning for Vision-Language Model with Unlabeled Data](https://openreview.net/forum?id=Hc71kKCEFG)


<p align="center"><img src="./files/task.png" align="center" width="250"></p>


In this work, we tackle a more realistic scenario in which only unlabeled data and the class-name set are available for each new class.

## Requirements

### Environment
conda create -n n2l python=3.9 

pip install -r requirements.txt

### Datasets
Prepare the datasets according to [ENGINE](https://github.com/LAMDA-CL/ICCV25-ENGINE) and modify the path in utils/data.py
## Run commands
Commands for different experinments are provided in n2l.sh

## Acknowledgement

This project is mainly based on [ENGINE](https://github.com/LAMDA-CL/ICCV25-ENGINE) and [RAIL](https://github.com/linghan1997/Regression-based-Analytic-Incremental-Learning).

## Citation

If you find this work helpful, please cite:
```
@inproceedings{linaming,
  title={Naming to Learn: Class Incremental Learning for Vision-Language Model with Unlabeled Data},
  author={Li, Qiwei and Yang, Xiaochen and Zhou, Jiahuan},
  booktitle={The Fourteenth International Conference on Learning Representations}
}
```

## Contact

Welcome to our Laboratory Homepage ([OV<sup>3</sup> Lab](https://zhoujiahuan1991.github.io/)) for more information about our papers, source codes, and datasets.
