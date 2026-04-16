# 数据集 Manifest 规范

分割 manifest 以“每张图像一行”的形式组织数据，同时覆盖阶段 1 的预标注和阶段 2 的人工精修流程。

## 字段说明
| 字段 | 说明 |
| --- | --- |
| `patient_id` | 稳定的患者标识 |
| `visit_id` | 就诊或采集会话标识 |
| `image_id` | 稳定不变的图像标识 |
| `image_path` | 原始图像路径 |
| `medsam2_mask_path` | MedSAM2 预标注 mask 路径 |
| `sam2_mask_path` | SAM2 预标注 mask 路径 |
| `refined_mask_path` | 人工精修后的最终 mask 路径 |
| `split` | 患者级别的数据集切分标签 |
| `notes` | 标注或 QA 备注 |

## 导出格式
- `CSV`：便于表格化查看和人工复核
- `JSON`：便于程序读取和自动化处理
