# Week 02 — Point Operations and Histogram Processing

> **วิชา:** 1322309 Computer Vision · **ผู้สอน:** Satida Sookpong · **ที่มา:** `docs/Week-02/week02.pptx.pdf` + `lab/Week-02/computervision_lab02.ipynb` · **ตำรา:** Szeliski, *Computer Vision: Algorithms and Applications* 2nd Ed. (2022) §3.1 · Gonzalez & Woods §3.2–3.3

## TL;DR
- **Point operator** = ค่าขาออกของ pixel ขึ้นกับค่า pixel นั้นเท่านั้น (ไม่ดูเพื่อนบ้าน): g(x) = h(f(x)) → ประมวลผลขนานได้เต็มที่
- **Gain/bias:** g = a·f + b — a คุม contrast, b คุม brightness · gain อย่างเดียวเป็น *linear*, ถ้ามี bias (b ≠ 0) เป็น *affine* (ไม่ผ่าน superposition)
- **Contrast stretch** ด้วย min/max พังเมื่อมี outlier → ใช้ **percentile 1% / 99%** แล้ว clip
- **Gamma:** g = 255·(f/255)^(1/γ) ยกบริเวณมืดมากกว่าบริเวณสว่าง · **LUT** (256 ช่อง) คำนวณครั้งเดียวแล้วเปิดตาราง → เร็วขึ้นมหาศาลกับภาพใหญ่
- **Histogram equalization:** ใช้ CDF เป็น transfer function f(I) = round((L−1)·c(I)) · ขยาย noise ในที่มืด (ความชัน = local gain)
- **CLAHE** = แบ่ง tile + **ตัด histogram ที่ clip limit** + bilinear interpolation ระหว่าง tile · ภาพสีต้องทำเฉพาะช่องความสว่าง (L ใน Lab) **ห้ามทำแยก R, G, B**

## 1. Part A — Point Operators (Szeliski §3.1.1)

### 1.1 Gain, bias และ spatially varying gain
- g(x) = a·f(x) + b (สมการ 3.3) · a > 0 ยืด/หด histogram (contrast) · b เลื่อน histogram ซ้าย–ขวา (brightness)
- a, b เปลี่ยนตามตำแหน่งได้ (3.4): graded density filter, แก้ **vignetting** (ขอบภาพมืดกว่ากลางภาพ)

### 1.2 Contrast stretching (โจทย์สไลด์ 5–7)
| | วิธีทำ | ผล |
|---|---|---|
| ภาพช่วง 60–180 ยืดเป็น 0–255 | 60a+b=0, 180a+b=255 | **a = 2.125, b = −127.5** |
| pixel ค่า 120 | 2.125·120 − 127.5 | **127.5** (จุดกึ่งกลางไปกึ่งกลางพอดี) |
| มี noise pixel เดียวค่า 250 | a = 255/190 | **a ≈ 1.34** ยืดแทบไม่ได้ผล |

- **Robust version:** `p1, p99 = np.percentile(img, [1, 99])` แล้วคำนวณ a, b จาก p1/p99 → pixel เสียไม่กี่ตัวไม่ขยับ percentile · pixel นอก [p1, p99] เกิน 0–255 หลังยืด จึงต้อง **clip**
- ตัวอย่างสไลด์ 7: ภาพ 10,000 pixel ช่วง 70–170 มี pixel เสีย 0 และ 255 อย่างละ 20 → min/max ให้ a = 1 (ภาพไม่เปลี่ยน) แต่ p1/p99 = 70/170 ให้ a = 2.55, b = −178.5 → pixel 120 ไปที่ 127.5

### 1.3 Linear vs Affine (superposition, สมการ 3.5)
- Linear operator: h(f₀ + f₁) = h(f₀) + h(f₁) · เช็คเร็ว: **h(0) = 0** และ **h(k·f) = k·h(f)**
- ทดสอบที่ f₀ = 10, f₁ = 20 (สไลด์ 10–11)
  - h(f) = 2f → 60 = 20+40 ✅ **linear**
  - h(f) = f + 50 → 80 ≠ 60+70 = 130 ❌ (ส่วนต่างเท่ากับ b พอดี เพราะฝั่งขวาบวก b สองครั้ง)
  - h(f) = f² → 900 ≠ 100+400 = 500 ❌
- **กราฟเป็นเส้นตรง ≠ linear** — ต้องผ่านจุด (0, 0) ด้วย
- ความเป็น linear บอกว่าสลับลำดับการดำเนินการได้หรือไม่ (ดู Lab 2.3: gamma กับ gain **ไม่ commute**)

### 1.4 Linear blend (3.6) และ compositing
- g = (1 − α)·f₀ + α·f₁ — dyadic (สองอินพุต) ใช้ทำ cross-dissolve
- โจทย์: f₀=80, f₁=200 → α=0.25 ได้ **110** · อยากได้ 170 ต้องใช้ **α = 0.75** (การหา α ย้อนกลับ = แนวคิด matting)

### 1.5 Gamma correction (3.7) และ Lookup Table
- ยกกำลัง 1/γ → บริเวณมืดสว่างขึ้นมากกว่าบริเวณสว่าง · γ มาก บริเวณมืดยิ่งถูกยก แต่ **noise ในที่มืดถูกยกตาม**
- **LUT:** uint8 มี input แค่ 256 ค่า → คำนวณล่วงหน้า 256 ค่าเก็บตาราง · `cv2.LUT(img, table)` (table ยาว 256) · ใช้ได้กับ gamma, contrast stretch, equalization ฯลฯ · **ใช้กับ float ไม่ได้** (input ไม่จำกัด)
- โจทย์ ภาพ 4K 3840×2160: คำนวณทีละ pixel = **8,294,400** ครั้ง · LUT = **256** ครั้ง → ลดลง **32,400 เท่า** (ภาพยิ่งใหญ่ LUT ยิ่งคุ้ม)

## 2. Part B — Color Transforms and Compositing (§3.1.2–3.1.3)
- **บวกค่าเท่ากันทุกช่อง:** สีจางลง (saturation ลด) · **บวกจนถูกตัดที่ 255:** สีเปลี่ยน (hue เลื่อน) · **คูณค่าคงที่:** สีคงเดิมจนกว่าจะถูกตัด
- **Compositing (3.8):** C = (1 − α)·B + α·F — alpha matte บอกความโปร่งแสงต่อ pixel · ขอบนุ่มของ α ทำให้ผลดูธรรมชาติ
- **Reflections add, they don't composite:** แสงสะท้อนบนกระจก *บวก* เข้ากับภาพข้างหลัง (เห็นทั้งสองพร้อมกัน) ไม่ใช่การบังกัน → แยกภาพสะท้อนออกยากมาก

## 3. Part C — Histograms and Equalization (§3.1.4)

### 3.1 Histogram และ CDF
- **Histogram h(I)** นับจำนวน pixel ที่แต่ละระดับ (ไม่บอกตำแหน่ง) · ดูรูปร่างแล้วรู้ปัญหา: มืด / สว่าง / contrast ต่ำ / contrast สูงจนถูกตัด
- **CDF (3.9):** c(I) = (1/N)·Σᵢ₌₀ᴵ h(i) — สัดส่วน pixel ที่ค่า ≤ I, อยู่ระหว่าง 0–1 เสมอ, ชันตรงที่ histogram สูง, แบนตรงที่ไม่มี pixel (Szeliski เปรียบเป็น percentile ของคะแนน)
- ตัวอย่างภาพ 4×4 (3 bit, L = 8, N = 16):

| I | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| h(I) | 2 | 3 | 5 | 3 | 1 | 0 | 1 | 1 |
| สะสม | 2 | 5 | 10 | 13 | 14 | 14 | 15 | 16 |
| c(I) | 0.125 | 0.313 | 0.625 | 0.813 | 0.875 | 0.875 | 0.938 | 1.000 |

  - ตรวจเสมอ: Σh = N และ c(ค่าสุดท้าย) = 1

### 3.2 Histogram equalization
- ใช้ CDF เป็น transfer function โดยตรง: **f(I) = round((L−1)·c(I))** → ช่วงที่ pixel หนาแน่นถูกยืด ช่วงว่างถูกบีบ
- จากตัวอย่างข้างบน mapping ได้ **[1, 2, 4, 6, 6, 6, 7, 7]** (ระดับ 3, 4, 5 ถูกรวมเป็น 6 → ข้อมูลที่รวมแล้ว **แยกกลับไม่ได้**)
- **ข้อผิดพลาดที่พบบ่อย:** ใช้ h แทน CDF · หารด้วยจำนวนระดับ (8) แทน N (16) · คูณ L แทน **L−1** · ปัดเศษก่อนคูณ (ปัดครั้งเดียวตอนท้าย) · ลืมระดับที่ไม่มี pixel
- **ตำรา vs OpenCV:**
  - ตำรา: f(I) = round((L−1)·c(I))
  - `cv2.equalizeHist`: f(I) = round((L−1)·(cdf(I) − cdf_min)/(N − cdf_min)) → ระดับมืดสุดเป็น 0 เสมอ
  - ตัวอย่าง: ระดับ 0 (2 pixel) ตำราได้ round(7·2/16) = **1**, OpenCV ได้ **0** · ถ้าข้อสอบให้สูตรตำรา ต้องเขียนเองด้วย `np.cumsum`

### 3.3 Partial equalization และปัญหา noise
- ผสม CDF กับ identity: **f(I) = α·c(I) + (1 − α)·I** (รูปเดียวกับ linear blend) · α = 0 → ภาพเดิม, α = 1 → equalization เต็ม · equalization เต็มมักทำให้ภาพ "แบน" ไม่ธรรมชาติ
- โจทย์ (I = 2, eq = 4.38): α=0.5 → 3.19 → **3** · α=0.25 → 2.59 → **3**
- **ทำไม noise โตขึ้น:** ความชันของ transfer function = gain เฉพาะที่ ≈ **(L−1)·h(I)/N** → สูงตรงที่ pixel หนาแน่น (ภาพมืด) · noise ขาออก ≈ σ × ความชัน
  - ตัวอย่าง: ท้องฟ้า 40% ของภาพอยู่ใน 10 ระดับ → ความชัน = 255×0.04 ≈ 10 → noise ±2 กลายเป็น ±20
- **Histogram matching:** ทำให้ histogram เหมือนเป้าหมายที่เลือก (ใช้ CDF ต้นทางแล้วหาค่าใน CDF เป้าหมายที่สัดส่วนเท่ากัน) · `skimage.exposure.match_histograms`

## 4. Part D — Locally Adaptive Equalization
- **Global:** transfer function เดียว → มุมมืดยังมืด · **Block:** แต่ละช่องปรับเอง แต่เห็นรอยต่อ · **Moving window:** histogram ใหม่รอบทุก pixel ไม่มีรอยต่อแต่ช้ามาก (เร่งได้โดยอัปเดตเฉพาะ pixel ที่เข้า/ออกหน้าต่าง)
- **CLAHE** (contrast-limited adaptive histogram equalization) 3 ขั้น:
  1. แบ่งภาพเป็น tile (เช่น 8×8) สร้าง histogram ต่อ tile
  2. **ตัด histogram ที่ clip limit** แล้วแจกส่วนเกินคืนทุก bin → จำกัดความชัน CDF = จำกัด gain สูงสุด
  3. สร้าง CDF ต่อ tile แล้วแปลง pixel ด้วย **bilinear interpolation** (3.10) ของสี่ tile รอบตัว → ไม่มีรอยต่อ และเร็วกว่า moving window มาก
- **CLAHE ลด noise เพราะขั้นที่ 2** ไม่ใช่เพราะแบ่ง tile — AHE (แบ่ง tile อย่างเดียว) ยังขยาย noise ในพื้นที่เรียบ
- โจทย์ clip limit: histogram [4, 28, 4, 4, 4, 4, 8, 8] (64 pixel), limit = 12
  - ส่วนเกิน = 28 − 12 = **16** · แจกคืน 16/8 = 2 ต่อ bin → **[6, 14, 6, 6, 6, 6, 10, 10]** (รวม 64)
  - การกระโดดของ CDF ที่ bin 1: 4/64→32/64 (0.44) ลดเหลือ 6/64→20/64 (**0.22**) → ยืดลดครึ่งหนึ่ง · แจกคืนรอบเดียวอาจเกิน limit เล็กน้อย (บาง implementation ตัดซ้ำ)
- **Soft histogramming (3.11):** แบ่งน้ำหนักเข้าหลาย bin ตามระยะ → histogram เปลี่ยนนุ่มนวลเมื่อขยับตำแหน่ง · จะกลับมาใน SIFT descriptor (สัปดาห์ 9)
- **OpenCV:** `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)`
  - `clipLimit` เป็นค่าสัมพัทธ์: เพดานต่อ bin = clipLimit × (pixel ต่อ tile) / 256 (เช่น 512×512, 8×8 → 4,096 pixel/tile, clipLimit 2 → เพดาน **32**)
  - clipLimit สูง → ใกล้ equalization ปกติ (noise มาก) · tile ละเอียด → ปรับตามบริเวณเล็กได้ดี แต่ดูไม่ธรรมชาติ
  - **ภาพสี:** แปลงเป็น Lab แล้วทำเฉพาะช่อง L

## 5. เลือกเครื่องมือให้เหมาะกับภาพ (สไลด์ 51)
| ปัญหา | เครื่องมือ | ข้อควรระวัง |
|---|---|---|
| ทั้งภาพมืด/สว่างไป | gain และ bias | ค่าเกิน 255 ถูกตัด กู้คืนไม่ได้ |
| contrast ต่ำ ไม่มี outlier | contrast stretch | outlier ตัวเดียวทำให้ไม่ได้ผล → ใช้ percentile |
| บริเวณมืดต้องยกมากกว่าบริเวณสว่าง | gamma | noise ในที่มืดถูกยกตาม |
| histogram กระจุก | equalization | ภาพแบน → ใช้ partial |
| แสงไม่สม่ำเสมอ | CLAHE | เลือก clipLimit/tileGridSize ด้วยตัวชี้วัด |
| ภาพสี | ปรับเฉพาะช่องความสว่าง | ห้ามปรับแยก R, G, B |

## 6. Lab 2 — สรุปงานที่ทำ (`lab/Week-02/computervision_lab02.ipynb`)
| ข้อ | งาน | ประเด็นสำคัญ |
|---|---|---|
| 2.1 | `my_hist`, `my_cdf`, `plot_color_hist` | เขียนเองโดยไม่ใช้ `calcHist`/`np.histogram` · ตรวจกับตัวอย่าง 4×4 และ `cv2.calcHist` |
| 2.2 | `gamma_loop` / `gamma_numpy` / `gamma_lut` / `apply_lut` | LUT ด้วย fancy indexing `lut[img]` ให้ผลเหมือน `cv2.LUT` เป๊ะ · วัดเวลาเป็น ns/pixel เทียบ python loop |
| 2.3 | Ex 3.1: gamma กับ gain **ไม่ commute** | สว่างขึ้น k=1.4 บนภาพ γ=2.2: A คูณบนค่า encoded (128→**179**) vs B ถอด gamma → คูณใน linear → clip ที่ 1 → ใส่ gamma กลับ (128→**149**) · B ถูกต้องทางกายภาพ |
| 2.4 | `equalize_map` (สูตรตำรา) และ `my_equalize` (สูตร OpenCV) | map ตัวอย่าง 4×4 = [1,2,4,6,6,6,7,7] · ผลต่างจาก `cv2.equalizeHist` ≤ 1 · จำนวนระดับที่ใช้จริงลดลงหลัง equalize |
| 2.5 | Equalize ภาพสี 4 วิธี (rgb / hsv-V / lab-L / ycrcb-Y) + `hue_shift_deg` | hue shift คิดแบบ**วงกลม** (350° กับ 10° ต่างกัน 20°) เฉพาะ pixel ที่ S>0.1 และ V>0.1 · **rgb แยกช่อง hue เพี้ยนมากที่สุด** |
| 2.6 | Partial equalization เลือก α ด้วยตัวชี้วัด | ใช้ RMS contrast คู่ noise gain · entropy ใช้เป็นตัวชี้วัด contrast ไม่ได้ เพราะ point operation **เพิ่ม entropy ไม่ได้** (รวมระดับได้ แยกไม่ได้) · เกณฑ์ที่ใช้: contrast สูงสุดภายใต้ noise gain ≤ 1.5 |
| 2.7 | `clip_histogram`, `bilinear` + grid search CLAHE | ทดสอบ clipLimit ∈ {1,2,4,8} × tile ∈ {4,8,16} เลือกตัวที่ contrast สูงสุดภายใต้ noise gain ≤ 1.5 แล้วเทียบกับ global equalization |
| 2.8 | `composite(F, B, alpha)`, `alpha_from_channel` | alpha เป็นสเกลาร์หรือภาพ (H, W) ได้ · demo วางนักบินอวกาศบนภาพกาแฟด้วย alpha ขอบนุ่ม |

## 7. จุดที่ต้องจำก่อนสอบ
- Linear ต้อง h(0)=0 และ h(kf)=k·h(f) · f + b คือ affine
- ปัดเศษ**ครั้งเดียวตอนท้าย** · ใช้ **L−1** ไม่ใช่ L · หารด้วย **N** (จำนวน pixel)
- ข้อสอบที่ให้สูตรตำรา อย่าใช้ `cv2.equalizeHist` ตอบ (คำตอบต่างได้)
- ความชันของ transfer function = gain เฉพาะที่ = ตัวขยาย noise → CLAHE แก้ด้วยการตัด histogram
- ภาพสี → ปรับเฉพาะช่องความสว่างเสมอ
