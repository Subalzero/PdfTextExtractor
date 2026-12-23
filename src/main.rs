use std::{error::Error, path::PathBuf, str::FromStr};

use opencv::{ core::{Mat, Size}, highgui, imgproc, prelude::* };
use opencv::core::{Point, Scalar, Vector};
use pdf_text_extractor::{PPDocLayoutv4, Task};
use pdfium_render::prelude::*;
use rsinference::Engine;
use pdf_text_extractor::models::paddleocrvl18::PaddleOCRVL18;

type Res<T> = Result<T, Box<dyn Error>>;

const LABELS: [&str; 25] = [
        "abstract",
        "algorithm",
        "aside_text",
        "chart",
        "content",
        "display_formula",
        "doc_title",
        "figure_title",
        "footer",
        "footer_image",
        "footnote",
        "formula_number",
        "header",
        "header_image",
        "image",
        "inline_formula",
        "number",
        "paragraph_title",
        "reference",
        "reference_content",
        "seal",
        "table",
        "text",
        "vertical_text",
        "vision_footnote",
];

fn page_to_mat(page: &PdfPage) -> Res<Mat> {
    let dpi: f32 = 400.0; // 72 = native size, ~150 for viewing, 300 for OCR
    let config = PdfRenderConfig::new().scale_page_by_factor(dpi / 72.0);
    let bitmap = page.render_with_config(&config)?;

    let w = bitmap.width() as i32;
    let h = bitmap.height() as i32;
    let bytes = bitmap.as_raw_bytes();

    let flat = Mat::from_slice(&bytes)?;
    let bgra = flat.reshape(4, h)?;
    assert_eq!(bgra.cols(), w);

    let mut bgr = Mat::default();
    imgproc::cvt_color_def(&bgra, &mut bgr, imgproc::COLOR_BGRA2BGR)?;

    Ok(bgr)
}


fn main() -> Result<(), Box<dyn Error>> {
    let engine = Engine::load(rsinference::EngineType::TensorRT)?;
    let doc_layout_path = "models/PP-DocLayoutv4/inference.onnx";
    let doc_detector = PPDocLayoutv4::new(&engine, doc_layout_path, 0.3, "GPU")?;
    let doc_ocr = PaddleOCRVL18::new(&engine)?;
    doc_detector.print_inputs_info();
    doc_detector.print_outputs_info();

    let pdfium = Pdfium::default();

    let doc = pdfium.load_pdf_from_file("test_pdf/CASIÑO_ORCR.pdf", None)?;
    println!("PDF file version: {:#?}", doc.version());
    let page = doc.pages().get(1)?;
    let text = page.text()?.all();         // String with the whole page's text
    println!("{text}");

    let mut bgr = page_to_mat(&page)?;

    let (bboxes, idx, rank) = doc_detector.run(&bgr)?;
    doc_ocr.run(&bgr, Task::OCR)?;

    let red = Scalar::new(0.0, 0.0, 255.0, 0.0);
    let blue = Scalar::new(255.0, 0.0, 0.0, 0.0);
    for &i in &idx {
        let row = &bboxes[i];
        let label = LABELS.get(row[0] as usize).map(|s| s.to_string()).unwrap();
        let quad: Vec<Point> = (0..4)
            .map(|k| Point::new(row[2 + 2 * k].round() as i32, row[3 + 2 * k].round() as i32))
            .collect();
        println!("{:3} {:20} {:.3} {:?}", rank[i], label, row[1], &row[2..10]);

        let mut pts = Vector::<Vector<Point>>::new();
        pts.push(Vector::from_iter(quad.iter().copied()));
        imgproc::polylines(&mut bgr, &pts, true, red, 2, imgproc::LINE_AA, 0)?;
        imgproc::put_text(
            &mut bgr,
            &format!("{}:{}", rank[i], label),
            quad[0],
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.6,
            blue,
            2,
            imgproc::LINE_AA,
            false,
        )?;
    }

    let max_h = 1000.0; // fit to screen height
    let scale = (max_h / bgr.rows() as f64).min(1.0); // never upscale
    let mut view = Mat::default();
    imgproc::resize(
        &bgr, &mut view,
        Size::new(0, 0), scale, scale,           // same factor on both axes
        imgproc::INTER_AREA,                     // best for shrinking
    )?;

    highgui::named_window("page", highgui::WINDOW_AUTOSIZE)?;
    highgui::imshow("page", &view)?;
    highgui::wait_key(0)?;

    Ok(())
}
