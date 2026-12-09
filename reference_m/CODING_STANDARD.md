# NGST MATLAB R2015a 复现工程代码与论文级绘图规范

本文档定义《Integrated Modeling and Dynamics Simulation for the Next Generation Space Telescope》（Olivier L. de Weck & David W. Miller, MIT SSL#5-99, June 1999）MATLAB R2015a 复现工程的统一编码、注释溯源、兼容与论文级可视化规范。

## 1. 变量命名规范（工程缩写标准）

- **对外接口零破坏原则**：所有公开函数名、跨模块结构体字段（如 `SYS_p`, `A_d1`, `K3_bar`, `rms_vec`, `f_hz`, `Sigma_q`）与 `.mat` 导出变量严格保留与论文符号一致的命名。
- **内部局部变量缩写表**：采用有明确工程语义的简短缩写，避免冗长全拼或无意义单字母：

| 英文全称 | 标准工程缩写 | 典型变量示例 |
| :--- | :--- | :--- |
| Angle | `Ang` | `angAlp1`, `angRoll`, `slwAngRad` |
| Frequency | `Feq` | `feqHzVec`, `feqDrv`, `feqIso` |
| Bandwidth | `Bw` | `bwAdcsHz`, `bwFsmHz` |
| Damping | `Damp` | `dampGlob`, `dampHarm`, `dampIso` |
| Stiffness | `Stiff` | `stiffGrpCell`, `stiffMat` |
| Mass / Inertia | `Mass` / `Inert` | `massDiagVec`, `inertBus` |
| Force / Torque | `Frc` / `Torq` | `frcAxi`, `torqLimNm` |
| Displacement / Velocity | `Disp` / `Vel` | `dispVec`, `velVec` |
| Sensitivity | `Sens` | `sensK1Mat`, `sensModVec` |
| Disturbance | `Dist` | `distCovMat`, `distIdx` |
| Control / Gain / Margin | `Ctrl` / `Gn` / `Mrg` | `ctrlMat`, `gnMat`, `mrgPhDeg` |
| Covariance / Residual | `Cov` / `Res` | `covGlobMat`, `resWfeNm` |
| Isolator / Saturation / Limit | `Iso` / `Sat` / `Lim` | `isoSys`, `satCnt`, `limRad` |
| Node / Element / Group / Mode | `Nod` / `Elem` / `Grp` / `Mod` | `numNod`, `elemId`, `grpIdx`, `modVec` |
| Ray / Pupil / Spot / StrainEnergy | `Ray` / `Pup` / `Spt` / `StrEn` | `numRay`, `pupYVec`, `sptZVec`, `strEnFrac` |
| Index / Number / Error | `Idx` / `Num` / `Err` | `idxCh`, `numSt`, `relErr` |
| Matrix / Vector / Time | `Mat` / `Vec` / `Tim` | `blkMat`, `eigVec`, `timInt` |
| Harmonic / Imbalance / Wheel / Speed | `Harm` / `Imb` / `Whl` / `Spd` | `harmFeqVec`, `imbScale`, `whlType`, `spdRpm` |

## 2. 注释与论文公式溯源规范

1. **统一文件头**：每个 `.m` 文件顶部须包含：功能简述、对应论文《de Weck & Miller (1999)》章节与公式/图表范围、输入输出说明、MATLAB R2015a 兼容声明。
2. **功能分节**：使用 `%% 1. ...`、`%% 2. ...` 清晰划分初始化、建模、求解、校验与绘图段落。
3. **公式出处备注**：在关键物理公式或矩阵构造处，使用 1 句简洁中文注明出处（例如 `% 式(2.14): 固有频率 Feq = sqrt(lambda)/(2*pi)`、`% 式(4.43): SVD 无损光学代理矩阵 K3_bar`），兼顾可读性与篇幅平衡。

## 3. MATLAB R2015a 与 GNU Octave 7.3.0 双向兼容约束

- 单文件单函数（脚本文件不含局部 `function` 块，避免 MATLAB R2016b+ 语法依赖）。
- 严格使用单引号字符串 `'...'`（禁止 R2017a+ 双引号 `"..."`）。
- 禁止使用 `tiledlayout`、`sgtitle`、`xline`、`yline`、`exportgraphics` 等 R2018b+ 新绘图函数；统一使用 `subplot`、`plot`、`legend`、`print('-dpng', '-r200', ...)`。

## 4. 论文级图表输出规范

- 统一白色画布 `'Color', 'w'`，字号 `10–11 pt`，开启 `grid on; box on`。
- 所有坐标轴必须标注完整物理量与单位（`[Hz]`、`[nm]`、`[mas]`、`[N^2/Hz]`、`[m]` 等）。
- 标题显式标注对应论文图号（如 `Fig. 2.8`, `Fig. 2.36`, `Fig. 2.42–2.43`, `Fig. 2.51`, `Fig. 3.4`, `Fig. 3.7`, `Fig. 3.16`, `Fig. 5.1/5.3/5.5/5.6/5.8/5.11`, `Fig. 6.2/6.3/6.7/6.10–6.12`, `p.189`）。
- NGST 科学指标基准线统一采用红色虚线（RMS WFE `157 nm`、RMS LOS `4.8 mas`）。
- 图例、柱顶数值与坐标刻度必须零遮挡、零溢出，统一以 `-r200` 高清导出 PNG。

## 5. MATLAB R2015a (Windows) 编码与语法补充约束

- **文件编码**：全部 `.m` 文件统一采用 **GBK (CP936)** 编码保存，确保在中文 Windows 下的 MATLAB R2015a（默认字符集为 GBK）中编辑器注释、命令行中文输出及 `\n` 转义符均无乱码、无吞字。
- **禁止链式索引**：严禁对函数返回值直接进行点号或下标链式索引（如 `solve_lyap_rms(...).rms_vec(1)`，此写法仅 Octave 支持，MATLAB R2015a 会报 `Undefined variable`），必须先赋给临时结构体变量再取字段。
