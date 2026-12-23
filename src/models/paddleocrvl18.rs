use std::cmp::{max, min};
use std::collections::HashMap;
use std::error::Error;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::LazyLock;
use opencv::core::{Mat, Size, CV_32F, Vector, split, Rect};
use opencv::imgproc;
use opencv::prelude::*;
use rsinference::{Engine, EngineType, InferInstance};
use rsinference::types::{Dtype, Tensor};
use tokenizers::{from_file, Tokenizer, EncodeOptions};

const IMAGE_TOKEN_ID: usize = 100295;
const VISION_START_TOKEN_ID: usize = 101305;
const EOS_TOKEN_ID: usize = 2;
const PATCH_SIZE: usize = 14;
const MERGE_SIZE: usize = 2;
const MIN_PIXELS: usize = 112_896;
const MAX_PIXELS: usize = 1_003_520;

const PROMPTS: LazyLock<HashMap<Task, &'static str>> = LazyLock::new( || {
    HashMap::from([
        (Task::OCR, "OCR:"),
        (Task::Table, "Table Recognition:"),
        (Task::Formula, "Formula Recognition:"),
        (Task::Chart, "Chart Recognition:"),
        (Task::Spotting, "Spotting:"),
        (Task::Seal, "Seal:")
    ])
});

type Res<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum Task {
    OCR,
    Table,
    Formula,
    Chart,
    Spotting,
    Seal
}

pub struct PaddleOCRVL18<'e> {
    vision_encoder: InferInstance<'e>,
    embedding: InferInstance<'e>,
    decoder_prefill: InferInstance<'e>,
    decoder_cached: InferInstance<'e>,
    tokenizer: Tokenizer
}

impl<'e> PaddleOCRVL18<'e> {
    pub fn new(engine: &'e Engine) -> Res<Self> {
        // For Tensorrt runtime only
        assert_eq!(engine.engine_type(), EngineType::TensorRT);

        let vision = r#"{
            "n_contexts": 1,
            "device_id": 0,
            "cuda_graph": false,
            "profile": {
                "pixel_values":   { "min": [576, 3, 14, 14], "opt": [1296, 3, 14, 14], "max": [5120, 3, 14, 14] },
                "image_grid_thw": { "min": [1, 3],           "opt": [1, 3],            "max": [1, 3] }
            }
        }"#;
        let prefill = r#"{
            "n_contexts": 1,
            "device_id": 0,
            "profile": {
                "inputs_embeds":  { "min": [1, 16, 1024],   "opt": [1, 512, 1024],    "max": [1, 1400, 1024] },
                "position_ids":   { "min": [3, 1, 16],      "opt": [3, 1, 512],       "max": [3, 1, 1400] },
                "attention_mask": { "min": [1, 1, 16, 16],  "opt": [1, 1, 512, 512],  "max": [1, 1, 1400, 1400] }
            }
        }"#;
        let embedding = r#"{
            "n_contexts": 1,
            "device_id": 0,
            "profile": {
                "input_ids": { "min": [1, 1], "opt": [1, 512], "max": [1, 1400] }
            }
        }"#;
        let cached = decoder_cached_config(2048);

        let vision_encoder_path = "models/PaddleOCR-VL-1.8/vision_encoder_trt.onnx";
        let embedding_path = "models/PaddleOCR-VL-1.8/embedding.onnx";
        let prefill_path = "models/PaddleOCR-VL-1.8/decoder_prefill.onnx";
        let cached_path = "models/PaddleOCR-VL-1.8/decoder_cached.onnx";
        let tokenizer_path = "models/PaddleOCR-VL-1.8/tokenizer.json";

        let vision_encoder = engine.create_infer_instance(&PathBuf::from_str(vision_encoder_path)?, Some(vision))?;
        let embedding = engine.create_infer_instance(&PathBuf::from_str(embedding_path)?, Some(embedding))?;
        let decoder_prefill = engine.create_infer_instance(&PathBuf::from_str(prefill_path)?, Some(prefill))?;
        let decoder_cached = engine.create_infer_instance(&PathBuf::from_str(cached_path)?, Some(cached.as_str()))?;
        let tokenizer = from_file(tokenizer_path).map_err(|e| -> Box<dyn std::error::Error> {e})?;

        Ok(Self {
            vision_encoder,
            embedding,
            decoder_prefill,
            decoder_cached,
            tokenizer
        })
    }

    pub fn run(&self, frame: &Mat, task: Task) -> Res<()> {
    // Todo
        let (pixel_values, image_grid_thw) = self.preprocess(frame, task)?;
        // image_features: [1260, 1024]
        let image_features = self.run_vision_encoder(pixel_values, &image_grid_thw)?;
        // input_ids: [1273]
        let input_ids = self.prompt_ids(image_features.shape[0] as usize, task)?;
        // input_embeds: [1, 1273, 1024]; image_token_count: [1260]
        let (input_embeds, image_token_count) = self.run_embedding(&input_ids, image_features)?;

        Ok(())
    }

    fn preprocess(&self, image: &Mat, task: Task) -> Res<(Tensor, Tensor)> {
        let mut rgb = Mat::default();
        imgproc::cvt_color_def(&image, &mut rgb, imgproc::COLOR_BGR2RGB)?;

        let mut resized = rgb;
        if task == Task::Spotting && max(resized.cols(), resized.rows()) < 1500 {
            let mut upscaled = Mat::default();
            imgproc::resize(
                &resized,
                &mut upscaled,
                Size::new(2 * resized.cols(), 2 * resized.rows()),
                0.0,
                0.0,
                imgproc::INTER_LANCZOS4
            )?;
            resized = upscaled;
        }

        let max_pixels = match task {
            Task::Spotting => (2048 * 28 * 28) as usize,
            _ => MAX_PIXELS
        };
        let (target_height, target_width) = smart_resize(resized.rows() as i64, resized.cols() as i64, max_pixels)?;
        let mut target = Mat::default();
        imgproc::resize(&resized, &mut target,
                        Size::new(target_width as i32, target_height as i32),
                        0.0,
                        0.0,
                        imgproc::INTER_CUBIC)?;
        resized = target;

        let mut pixels = Mat::default();
        resized.convert_to(&mut pixels, CV_32F, 1.0 / 127.5, -1.0)?;

        let grid_height = target_height / PATCH_SIZE as i64;
        let grid_width = target_width / PATCH_SIZE as i64;

        let mut patches = Vec::<u8>::with_capacity(
            (grid_height * grid_width) as usize * 3 * PATCH_SIZE * PATCH_SIZE * size_of::<f32>());

        let mut channels = Vector::<Mat>::default();
        split(&pixels, &mut channels)?;

        let r = channels.get(0)?;
        let g = channels.get(1)?;
        let b = channels.get(2)?;

        for gy in 0..grid_height as usize {
            for gx in 0..grid_width as usize {
                let rect = Rect::new(
                    (gx * PATCH_SIZE) as i32,
                    (gy * PATCH_SIZE) as i32,
                    PATCH_SIZE as i32,
                    PATCH_SIZE as i32);
                let r_roi = r.roi(rect)?.clone_pointee();
                let g_roi = g.roi(rect)?.clone_pointee();
                let b_roi = b.roi(rect)?.clone_pointee();

                patches.extend_from_slice(r_roi.data_bytes()?);
                patches.extend_from_slice(g_roi.data_bytes()?);
                patches.extend_from_slice(b_roi.data_bytes()?);

            }
        }

        let mut grid_dims = Vec::<u8>::with_capacity(3 * size_of::<i64>());
        grid_dims.extend_from_slice(&1i64.to_ne_bytes());
        grid_dims.extend_from_slice(&grid_height.to_ne_bytes());
        grid_dims.extend_from_slice(&grid_width.to_ne_bytes());

        let mut inputs_info = self.vision_encoder.inputs_info()?;
        let image_grid_info = inputs_info.remove(1);
        let pixel_info = inputs_info.remove(0);
        let pixel_values = Tensor {
            name: pixel_info.name,
            shape: vec![grid_height * grid_width, 3, 14, 14],
            dtype: pixel_info.dtype,
            data: patches
        };
        let image_grid_thw = Tensor {
            name: image_grid_info.name,
            shape: image_grid_info.shape,
            dtype: image_grid_info.dtype,
            data: grid_dims
        };


        Ok((pixel_values, image_grid_thw))
    }

    fn run_vision_encoder(&self, pixel_values: Tensor, image_grid_thw: &Tensor) -> Res<Tensor> {
        let id = self.vision_encoder.infer(&[pixel_values, image_grid_thw.clone()])?;
        let mut outputs = self.vision_encoder.get_results(id)?;

        Ok(outputs.remove(0))
    }

    fn prompt_ids(&self, visual_tokens: usize, task: Task) -> Res<Vec<i64>> {
        let prompt = format!(
            "<|begin_of_sentence|>User: <|IMAGE_START|>{}<|IMAGE_END|>{}\nAssistant:\n",
            "<|IMAGE_PLACEHOLDER|>".repeat(visual_tokens),
            PROMPTS.get(&task).unwrap()
        );

        let encoding = self.tokenizer.encode(prompt, &EncodeOptions::no_specials())
            .wait()
            .map_err(|e| -> Box<dyn Error> {e})?;
        let ids = encoding[0].ids();

        let image_tokens = ids.iter().filter(|&&id| id == IMAGE_TOKEN_ID as u32).count();
        if image_tokens != visual_tokens {
            return Err("tokenizer did not preserve one image placeholder per vision embedding".into());
        }

        Ok(ids.iter().map(|&id| id as i64).collect())
    }

    fn run_embedding(&self, input_ids: &[i64], image_features: Tensor) -> Res<(Tensor, usize)> {
        let input_info = self.embedding.input_info(0)?;
        let input_ids_tensor = Tensor {
            name: input_info.name,
            shape: vec![1, input_ids.len() as i64],
            dtype: input_info.dtype,
            data: input_ids.iter().flat_map(|&id| id.to_ne_bytes()).collect()
        };

        let id = self.embedding.infer(&[input_ids_tensor])?;
        let mut outputs = self.embedding.get_results(id)?;

        // input_embeds: [1, 1273, 1024]
        let mut input_embeds = outputs.remove(0);

        let row_bytes = input_embeds.data.len() / input_ids.len();

        let mut image_feature = image_features.data.chunks_exact(row_bytes);
        for (row_iter, &id) in input_embeds.data.chunks_exact_mut(row_bytes).zip(input_ids) {
            if id == IMAGE_TOKEN_ID as i64 {
                row_iter.copy_from_slice(image_feature.next().ok_or("not enough image features")?);
            }
        }

        Ok((input_embeds, image_features.shape[0] as usize))
    }

    fn prefill_position_ids(
        &self,
        input_ids: &[i64],
        grid: &Tensor,
    ) -> Res<(Tensor, i64)> {
        // 1. Find vision start token
        let start_index = input_ids
            .iter()
            .position(|&id| id == VISION_START_TOKEN_ID as i64)
            .ok_or("prompt lacks the vision start token")?;

        let image_index = start_index + 1;

        // 2. Validate image token
        if input_ids.get(image_index) != Some(&(IMAGE_TOKEN_ID as i64)) {
            return Err("vision start token is not followed by an image token".into());
        }

        // 3. Read image grid
        let grid_vals = to_i64(grid);

        if grid_vals.len() < 3 {
            return Err("invalid image grid dimensions".into());
        }

        let (grid_time, grid_height, grid_width) =
            (grid_vals[0], grid_vals[1], grid_vals[2]);

        let merge_size = MERGE_SIZE as i64;

        if grid_time <= 0
            || grid_height <= 0
            || grid_width <= 0
            || grid_height % merge_size != 0
            || grid_width % merge_size != 0
        {
            return Err("invalid image grid dimensions".into());
        }

        let llm_height = grid_height / merge_size;
        let llm_width = grid_width / merge_size;

        // 4. Calculate visual token count
        let visual_tokens = grid_time * llm_height * llm_width;

        let visual_tokens = usize::try_from(visual_tokens)
            .map_err(|_| "invalid visual token count")?;

        // 5. Validate image placeholder span
        let image_end = image_index
            .checked_add(visual_tokens)
            .ok_or("image token range overflow")?;

        let image_tokens = input_ids
            .get(image_index..image_end)
            .ok_or("image placeholder span exceeds input length")?;

        if image_tokens
            .iter()
            .any(|&id| id != IMAGE_TOKEN_ID as i64)
        {
            return Err(
                "prompt image placeholder span does not match the image grid".into()
            );
        }

        // 6. Allocate position IDs
        let mut positions = vec![
            Vec::<i64>::with_capacity(input_ids.len()),
            Vec::<i64>::with_capacity(input_ids.len()),
            Vec::<i64>::with_capacity(input_ids.len()),
        ];

        // 7. Text positions before image
        for i in 0..image_index {
            let pos = i as i64;

            for dim in 0..3 {
                positions[dim].push(pos);
            }
        }

        // 8. Generate 3D image positions
        for t in 0..grid_time {
            for h in 0..llm_height {
                for w in 0..llm_width {
                    positions[0].push(t + image_index as i64);
                    positions[1].push(h + image_index as i64);
                    positions[2].push(w + image_index as i64);
                }
            }
        }

        // 9. Generate trailing text positions
        let trailing_length = input_ids.len() - image_end;

        let trailing_start = positions
            .iter()
            .flat_map(|dim| dim.iter())
            .copied()
            .max()
            .unwrap_or(0) + 1;

        for i in 0..trailing_length {
            let pos = trailing_start + i as i64;

            for dim in 0..3 {
                positions[dim].push(pos);
            }
        }

        // 10. Validate final sequence length
        if positions.iter().any(|dim| dim.len() != input_ids.len()) {
            return Err("computed multimodal position length is inconsistent".into());
        }

        // 11. Calculate RoPE delta
        let max_position = positions
            .iter()
            .flat_map(|dim| dim.iter())
            .copied()
            .max()
            .unwrap_or(0);

        let rope_delta = max_position + 1 - input_ids.len() as i64;

        // 12. Construct tensor [3, 1, sequence_length]
        let flat_positions: Vec<i64> = positions.into_iter().flatten().collect();

        let position_ids = Tensor {
            name: "position_ids".to_string(),
            shape: vec![3, 1, input_ids.len() as i64],
            dtype: Dtype::I64,
            data: flat_positions.into_iter().flat_map(|p| p.to_ne_bytes()).collect()
        };

        Ok((position_ids, rope_delta))
    }
}

fn decoder_cached_config(max_past: usize) -> String {
    let mut profile = vec![
        r#""inputs_embeds": {"min": [1,1,1024], "opt": [1,1,1024], "max": [1,1,1024]}"#.to_string(),
        r#""position_ids": {"min": [3,1,1], "opt": [3,1,1], "max": [3,1,1]}"#.to_string(),
        format!(r#""attention_mask": {{"min": [1,1,1,17], "opt": [1,1,1,641], "max": [1,1,1,{}]}}"#, max_past + 1),
    ];
    for i in 0..18 {
        for kind in ["key", "value"] {
            profile.push(format!(
                r#""past_{kind}_{i}": {{"min": [1,2,16,128], "opt": [1,2,640,128], "max": [1,2,{max_past},128]}}"#
            ));
        }
    }
    format!(r#"{{"n_contexts": 1, "device_id": 0, "cuda_graph": false, "profile": {{{}}}}}"#, profile.join(","))
}

fn smart_resize(mut height: i64, mut width: i64, max_pixels: usize) -> Res<(i64, i64)> {
    let factor = (PATCH_SIZE * MERGE_SIZE) as i64;
    if height < factor {
        width = ((width * factor) as f32 / height as f32).round() as i64;
        height = factor;
    }
    if width < factor {
        height = ((height * factor) as f32 / width as f32).round() as i64;
        width = factor;
    }
    if max(height, width) as f32 / min(height, width) as f32 > 200f32 {
        return Err("Image aspect ratio must be below 200".into());
    }

    let mut resized_height = (height as f32 / factor as f32).round() as i64 * factor;
    let mut resized_width = (width as f32 / factor as f32).round() as i64 * factor;

    if resized_height * resized_width > max_pixels as i64 {
        let beta = ((height * width) as f32 / max_pixels as f32).sqrt();
        resized_height = (height as f32 / beta / factor as f32) as i64 * factor;
        resized_width = (width as f32 / beta / factor as f32) as i64 * factor;
    }
    else if resized_height * resized_width < MIN_PIXELS as i64 {
        let beta = (MIN_PIXELS as f32 / (height * width) as f32).sqrt();
        resized_height = (height as f32 * beta / factor as f32).ceil() as i64 * factor;
        resized_width = (width as f32 * beta / factor as f32).ceil() as i64 * factor;
    }

    Ok((resized_height, resized_width))
}

fn to_i64(tensor: &Tensor) -> Vec<i64> {
    assert_eq!(tensor.dtype, Dtype::I64);

    tensor.data.chunks_exact(size_of::<i64>())
        .map(|c| i64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}


