use std::{error::Error, path::PathBuf, str::FromStr};

use opencv::{core::{CV_32F, Mat, MatTraitConst, MatTraitConstManual, Size, Vector, split}, imgproc};
use opencv::core::Rect;
use pdfium_render::prelude::PdfBitmapFormat::BGR;
use rsinference::{Engine, EngineType, InferInstance, types::{Dtype, Tensor, TensorInfo}};
use crate::models::order;

type Res<T> = Result<T, Box<dyn Error>>;

pub struct PPDocLayoutv4<'e> {
    infer_instance: InferInstance<'e>,
    engine_type: EngineType,
    input_width: f32,
    input_height: f32,
    threshold: f32,

    inputs_info: Vec<TensorInfo>,
    outputs_info: Vec<TensorInfo>
}

impl<'e> PPDocLayoutv4<'e> {
    pub fn new(engine: &'e Engine, model: &str, thresh: f32, device: &str) -> Res<Self> {
        let engine_type = engine.engine_type();
        let cfg = match engine_type {
            rsinference::EngineType::TensorRT => {
                let config = r#"{
                    "n_contexts": 2,
                    "device_id": 0,
                    "profile": {
                        "image": {
                            "min": [1, 3, 800, 800],
                            "opt": [1, 3, 800, 800],
                            "max": [8, 3, 800, 800]
                        },
                        "im_shape": {
                            "min": [1, 2],
                            "opt": [1, 2],
                            "max": [8, 2]
                        },
                        "scale_factor": {
                            "min": [1, 2],
                            "opt": [1, 2],
                            "max": [8, 2]
                        }
                    }
                }"#;
                Some(config.to_string())
            },
            rsinference::EngineType::OpenVINO => {
                let str = format!(r#"{{
                    "device": "{}"
                }}"#, device);
                Some(str)
            },
            rsinference::EngineType::ONNX => None,
            _ => None,
        };
        println!("Running config: {:#?}", cfg);
        let model_path = PathBuf::from_str(model)?;
        let infer_instance = engine.create_infer_instance(&model_path, cfg.as_deref())?;
        let inputs_info = infer_instance.inputs_info()?;
        let input_width = inputs_info[1].shape[3] as f32;
        let input_height = inputs_info[1].shape[2] as f32;
        let outputs_info = infer_instance.outputs_info()?;

        Ok(Self {
            infer_instance,
            engine_type,
            input_width,
            input_height,
            threshold: thresh,
            inputs_info,
            outputs_info
        })
    }

    pub fn print_inputs_info(&self) {
        for (i, info) in self.inputs_info.iter().enumerate() {
            println!("Input tensor {i}: {:#?}", info);
        }
    }

    pub fn print_outputs_info(&self) {
        for (i, info) in self.outputs_info.iter().enumerate() {
            println!("Output tensor {i}: {:#?}", info);
        }
    }

    fn preprocess(&self, frame: &Mat) -> Res<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let w = frame.cols();
        let h = frame.rows();

        let w_scale = 800.0 / w as f32;
        let h_scale = 800.0 / h as f32;

        let im_shape = f32_bytes(&[self.input_height, self.input_width]);
        let scale_factor = f32_bytes(&[h_scale, w_scale]);

        let mut rgb = Mat::default();
        imgproc::cvt_color_def(&frame, &mut rgb, imgproc::COLOR_BGR2RGB)?;
        let mut resized = Mat::default();
        imgproc::resize(
            &rgb, 
            &mut resized, 
            Size::new(self.input_width as i32, self.input_height as i32), 
            0.0, 
            0.0, 
            imgproc::INTER_CUBIC)?;

        let mut normalized = Mat::default();
        resized.convert_to(&mut normalized, CV_32F, 1.0 / 255.0, 0.0)?;

        let mut channels = Vector::<Mat>::new();
        split(&normalized, &mut channels)?;

        let mut bytes = Vec::<u8>::with_capacity(800 * 800 * 3 * 4);
        for c in channels {
            bytes.extend_from_slice(c.data_bytes()?);
        }

        Ok((bytes, im_shape, scale_factor))
    }

    pub fn run(&self, frame: &Mat) -> Res<(Vec<Vec<f32>>, Vec<usize>, Vec<usize>)> {
        let (image, im_shape, scale_factor) = self.preprocess(frame)?;
        let image = Tensor {
            name: "image".to_string(),
            shape: [1, 3, 800, 800].to_vec(),
            dtype: Dtype::F32,
            data: image
        };
        let im_shape = Tensor {
            name: "im_shape".to_string(),
            shape: [1, 2].to_vec(),
            dtype: Dtype::F32,
            data: im_shape
        };
        let scale_factor = Tensor {
            name: "scale_factor".to_string(),
            shape: [1, 2].to_vec(),
            dtype: Dtype::F32,
            data: scale_factor
        };

        let id = self.infer_instance.infer(&[im_shape, scale_factor, image])?;
        let outputs = self.infer_instance.get_results(id)?;

        self.postprocess(&outputs)
    }

    fn postprocess(&self, outputs: &[Tensor]) -> Res<(Vec<Vec<f32>>, Vec<usize>, Vec<usize>)> {
        let [bbox_pred, bbox_num, qi, rel, roor] = &outputs[..5] else {
            return Err("Expected exactly 5 tensors".into());
        };
        let n = to_i32(&bbox_num)[0] as usize;
        let det = self.postprocess_detect(bbox_pred, n);
        let qi_all = to_i64(qi);
        let rel = to_f32(rel);
        let roor = to_f32(roor);
        let q = 300usize;

        // Threshold
        let mut rows = Vec::<Vec<f32>>::new();
        let mut qi = Vec::<i64>::new();
        for (r, row) in det.into_iter().enumerate() {
            if row[1] > self.threshold && row[0] > -1.0 {
                rows.push(row);
                qi.push(qi_all[r]);
            }
        }

        // Reading order
        let rank = order::compute_reading_order(&qi, q, &rel[..q * q], &roor[..q * q]);
        let mut idx: Vec<usize> = (0..rows.len()).collect();
        idx.sort_by_key(|&i| rank[i]);

        Ok((rows, idx, rank))
    }

    fn postprocess_detect(&self, det: &Tensor, num: usize) -> Vec<Vec<f32>> {
        let data = to_f32(det);

        data.chunks_exact(10)
            .take(num)
            .map(|c| c.to_vec())
            .collect()
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn to_i32(tensor: &Tensor) -> Vec<i32> {
    assert_eq!(tensor.dtype, Dtype::I32);

    tensor.data.chunks_exact(size_of::<i32>())
        .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn to_i64(tensor: &Tensor) -> Vec<i64> {
    assert_eq!(tensor.dtype, Dtype::I64);

    tensor.data.chunks_exact(size_of::<i64>())
        .map(|c| i64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn to_f32(tensor: &Tensor) -> Vec<f32> {
    assert_eq!(tensor.dtype, Dtype::F32);

    tensor.data.chunks_exact(size_of::<f32>())
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}