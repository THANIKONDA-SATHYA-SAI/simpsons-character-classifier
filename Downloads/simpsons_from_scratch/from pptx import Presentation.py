from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement

# === Load your original presentation ===
input_file = "SLIDES_FINAL.pptx"
output_file = "SLIDES_FINAL_INTERACTIVE_2025.pptx"

prs = Presentation(input_file)

# === Define 2025 Theme Colors ===
BACKGROUND_COLOR = RGBColor(5, 10, 25)      # Deep navy
ACCENT_COLOR = RGBColor(0, 194, 255)        # Cyan
ACCENT_YELLOW = RGBColor(255, 230, 0)       # Yellow highlight
TEXT_COLOR = RGBColor(255, 255, 255)        # White text

# === Apply Modern 2025 Background to All Slides ===
for slide in prs.slides:
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = BACKGROUND_COLOR

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for p in shape.text_frame.paragraphs:
            for run in p.runs:
                run.font.name = 'Inter'
                run.font.size = Pt(20)
                run.font.color.rgb = TEXT_COLOR

# === Add Interactive Navigation Buttons (Main Sections) ===
def add_nav_buttons(slide, home=False, next=False, back=False, demo=False):
    left = Inches(8.5)
    top = Inches(6.5)
    width = Inches(1.0)
    height = Inches(0.4)
    color = ACCENT_COLOR

    if home:
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
        shape.text = "Home"
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.text_frame.text = "Home"
        shape.text_frame.paragraphs[0].font.color.rgb = TEXT_COLOR
        shape.text_frame.paragraphs[0].font.bold = True

    if next:
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left - Inches(1.2), top, width, height)
        shape.text = "Next"
        shape.fill.solid()
        shape.fill.fore_color.rgb = ACCENT_YELLOW
        shape.text_frame.paragraphs[0].font.color.rgb = TEXT_COLOR
        shape.text_frame.paragraphs[0].font.bold = True

    if back:
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left - Inches(2.4), top, width, height)
        shape.text = "Back"
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.text_frame.paragraphs[0].font.color.rgb = TEXT_COLOR
        shape.text_frame.paragraphs[0].font.bold = True

    if demo:
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left - Inches(3.6), top, width, height)
        shape.text = "Demo"
        shape.fill.solid()
        shape.fill.fore_color.rgb = ACCENT_YELLOW
        shape.text_frame.paragraphs[0].font.color.rgb = TEXT_COLOR
        shape.text_frame.paragraphs[0].font.bold = True


# === Add navigation buttons to specific slides ===
for i, slide in enumerate(prs.slides):
    if i in [0, 3, 6, 9]:  # Example indices for major sections
        add_nav_buttons(slide, home=True, next=True, back=True)
    if "DEMO" in [shape.text.upper() for shape in slide.shapes if shape.has_text_frame]:
        add_nav_buttons(slide, demo=True)

# === Save the new interactive presentation ===
prs.save(output_file)

print(f"✅ Interactive 2025 PowerPoint created: {output_file}")
