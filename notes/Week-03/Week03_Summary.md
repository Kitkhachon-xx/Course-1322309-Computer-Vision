# Week 03 — Linear Filtering and Frequency

> **วิชา:** 1322309 Computer Vision · **ผู้สอน:** Satida Sookpong · **ที่มา:** `docs/Week-03/week03.pptx.pdf`, `lab/Week-03/computervision_lab03.ipynb` · **ตำรา:** Szeliski, *Computer Vision* 2nd Ed. (2022) §3.2, §3.4, §3.5

## TL;DR
- **Linear filter** = ผลรวมถ่วงน้ำหนักของ pixel ในหน้าต่าง · `cv2.filter2D` คำนวณ **correlation** ถ้าต้องการ convolution ต้อง `cv2.flip(K, -1)` ก่อน
- ผลรวม kernel = 1 → ความสว่างคงเดิม (เบลอ, sharpen) · = 0 → ตอบเฉพาะที่ค่าเปลี่ยน (Sobel, Laplacian)
- kernel มีค่าลบ → ใช้ `ddepth=cv2.CV_32F` ไม่เช่นนั้นค่าลบถูกตัดเป็น 0 โดยไม่มี error
- **Separable** ลดงานจาก K² เหลือ 2K · **integral image** หาผลรวมสี่เหลี่ยมใด ๆ ด้วย 4 ค่า
- ขอบคม = ความถี่สูง · ก่อนย่อภาพต้องกรอง low-pass กัน **aliasing**

## 1. แนวคิดหลัก

### 1.1 Correlation และ convolution (Part A)
- Correlation (3.12): วาง kernel ทับหน้าต่าง คูณทีละช่องแล้วบวก
- Convolution (3.14): กลับ kernel 180° ก่อนคูณ
- กับ impulse: convolution คืน kernel เดิม, correlation คืน kernel กลับด้าน
- สองแบบเท่ากันเมื่อ kernel หมุน 180° แล้วเหมือนเดิม (box, Gaussian, Laplacian) · Sobel x ได้เครื่องหมายตรงข้าม
- **LSI** (linear shift-invariant): superposition + เลื่อน input แล้ว output เลื่อนตาม · เขียนเป็น convolution ได้ · 1D เขียนเป็น g = Hf (H เป็น Toeplitz และ sparse)
- Box 3×3 ทำขอบ 10→50 เป็น 10 → 23.3 → 36.7 → 50 จึงดูไม่ชัด

**ตัวอย่าง 1D:** f = [0,0,1,0,0], h = [1,2,3] → correlation = [0,3,2,1,0] · convolution = [0,1,2,3,0]

**ตัวอย่าง 2D:** P = [5 2 0; 3 1 2; 0 4 8], K = [2 0 0; 0 1 0; 0 0 −1] ที่ pixel กลาง → correlation = **3**, convolution = **12**

### 1.2 Padding (Part B)
สัญญาณ [1,2,3,4] เติมซ้าย 2 ค่า

| โหมดในสไลด์ | ค่าที่เติม | OpenCV | NumPy `np.pad` | SciPy `ndimage` |
|---|---|---|---|---|
| zero | 0 0 | `BORDER_CONSTANT` | `constant` | `constant` |
| clamp | 1 1 | `BORDER_REPLICATE` | `edge` | `nearest` |
| wrap | 3 4 | `BORDER_WRAP` | `wrap` | `wrap` |
| mirror (ไม่ซ้ำขอบ) | 3 2 | `BORDER_REFLECT_101` (ค่าเริ่มต้น) | `reflect` | `mirror` |
| reflect (ซ้ำขอบ) | 2 1 | `BORDER_REFLECT` | `symmetric` | `reflect` |

(ช่อง zero/clamp ของ `constant` เป็นชื่อฟังก์ชันมาตรฐาน (เพิ่มเติม))

- box ขนาด 3 ที่ค่าแรก: zero → 1.0 · clamp → 1.33 · zero ทำให้ขอบภาพมืด
- เลือกโหมด: เบลอภาพถ่าย → REFLECT_101 · อนุพันธ์ → REPLICATE/REFLECT_101 · นอกภาพดำจริง → CONSTANT · ลายคาบ/FFT → WRAP · วัดค่าใกล้ขอบ → ตัดขอบทิ้ง

### 1.3 Separable และ kernel สำคัญ (Part C)
- K = v·hᵀ (3.20): ทำแนวนอนแล้วแนวตั้ง · K² → 2K ต่อ pixel · ตรวจด้วย SVD ว่ามี singular value ไม่เป็นศูนย์ตัวเดียว
- **Gaussian:** แยกได้และสมมาตรรอบแกนหมุน (ตัวเดียวที่มีทั้งสองอย่าง) · กว้างราว ±3σ · ต้อง normalize
- `GaussianBlur(img, (0,0), σ)` เลือก ksize เอง ≈ 6σ+1 (uint8), 8σ+1 (float32)
- **LoG** หาขอบและจุดเด่น · **DoG** ประมาณ LoG ได้และเร็วกว่า เป็น band-pass
- **Steerable filter:** ผสมอนุพันธ์แนว x และ y ได้อนุพันธ์ทุกทิศ
- **Unsharp mask** (3.22, จาก Lab): g = f + γ(f − blur) · γ มากเกินเกิด halo

### 1.4 Integral image (Part D)
- s(i,j) = ผลรวมจากมุมบนซ้ายถึง (i,j) สร้างได้ในการวิ่งผ่านภาพรอบเดียว
- `cv2.integral` ได้ขนาด (H+1)×(W+1) แถวและคอลัมน์แรกเป็น 0
- แถว r0…r1 คอลัมน์ c0…c1 (รวมปลาย): `S = ii[r1+1,c1+1] − ii[r0,c1+1] − ii[r1+1,c0] + ii[r0,c0]`

### 1.5 Fourier (Part E)
- ป้อน sine เข้า linear filter ได้ sine ความถี่เดิม เปลี่ยนแค่ขนาดและเฟส
- low-pass → ขอบไม่คม · high-pass → เหลือขอบและ noise
- DFT: FFT ใช้ O(N log N) · H(0) = DC · `np.fft` ไม่มีตัวคูณ 1/N แบบ Szeliski
- สเปกตรัม 2D: ลายหนึ่งให้ยอดสองจุด ตั้งฉากกับแนวลาย · ลายถี่ขึ้น ยอดห่างจากกลาง
- แสดงผลด้วย `fftshift` + `log(1+|F|)`
- ideal low-pass เกิด **ringing** · Gaussian low-pass ไม่เกิด

### 1.6 Pyramids (Part F)
- **Decimation:** กรอง low-pass แล้วเก็บทุก r pixel · ไม่กรองก่อนเกิด aliasing
- **Gaussian pyramid:** เบลอแล้วย่อซ้ำ · **Laplacian pyramid:** เก็บผลต่างระหว่างชั้น L0 = G0 − pyrUp(G1) ประกอบกลับได้ภาพเดิม
- ภาพ 1024×1024: ชั้น 1–3 = 262,144 / 65,536 / 16,384 pixel · ทั้ง pyramid = 4/3 N² (เพิ่ม **33%**)

## 2. คำศัพท์
| คำศัพท์ | ความหมาย |
|---|---|
| kernel | ตารางน้ำหนักของหน้าต่าง |
| ddepth | ชนิดข้อมูลของภาพผลลัพธ์ |
| anchor | จุดอ้างอิงของ kernel (ขนาดคู่ต้องระวัง) |
| DC | ความถี่ศูนย์ = ค่าเฉลี่ย |
| aliasing | ลายปลอมจากการ subsample โดยไม่กรอง |

## 3. เลือกวิธี implement
| สถานการณ์ | วิธี | เหตุผล |
|---|---|---|
| kernel เล็ก 3×3, 5×5 | `filter2D` | วิธีอื่นไม่คุ้ม overhead |
| kernel ใหญ่ที่แยกได้ | `sepFilter2D` | K² → 2K |
| box ใหญ่มาก | integral image | เวลาคงที่ไม่ขึ้นกับขนาด |
| kernel ใหญ่ที่แยกไม่ได้ | FFT | ไม่ขึ้นกับขนาด kernel |
| เบลอลด noise | Gaussian | box มี sidelobe ปล่อยความถี่สูงผ่าน |
| ย่อภาพ | `pyrDown` / `INTER_AREA` | กรองก่อนย่อ |

## 4. โค้ดที่ต้องจำ
```python
g_corr = cv2.filter2D(img, cv2.CV_32F, K)                    # correlation
g_conv = cv2.filter2D(img, cv2.CV_32F, cv2.flip(K, -1))      # convolution
out    = cv2.blur(img, (61, 61), borderType=cv2.BORDER_CONSTANT)
gx     = cv2.Sobel(gray, cv2.CV_32F, 1, 0)                   # ขอบแนวตั้ง
gy     = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
mag    = cv2.magnitude(gx, gy)
sharp  = cv2.addWeighted(img, 1 + g, blur, -g, 0)            # unsharp mask
ii     = cv2.integral(gray)
G1     = cv2.pyrDown(G0)
L0     = G0.astype(np.float32) - cv2.pyrUp(G1, dstsize=(W, H)).astype(np.float32)
```

## 5. จุดที่มักสับสน
- `cv2.filter2D` คือ correlation ไม่ใช่ convolution
- `cv2.blur` ต้องเขียน `borderType=` เพราะอาร์กิวเมนต์ตัวที่สามคือ `dst` (เพิ่มเติม)
- `reflect` ของ NumPy = `REFLECT_101` ของ OpenCV ไม่ใช่ `REFLECT`
- kernel `[-1,0,1]` บนแถว [10,10,50,50,10,10]: uint8 → [0,40,40,0,0,0] · CV_32F → [0,40,40,−40,−40,0]
- `dstsize` เป็น (กว้าง, สูง) แต่ `shape` เป็น (สูง, กว้าง)
- `ii` เลื่อนไป 1 ช่องเมื่อเทียบกับภาพ

## 6. คำถามทบทวน
1. `filter2D` จะให้ convolution ต้องทำอย่างไร
   <details><summary>เฉลย</summary>

   `cv2.flip(K, -1)` ก่อน (kernel ขนาดคู่ต้องเลื่อน anchor ด้วย)
   </details>
2. kernel ใดให้ผล correlation และ convolution เท่ากัน
   <details><summary>เฉลย</summary>

   kernel ที่ h(−k,−l) = h(k,l) เช่น box, Gaussian, Laplacian
   </details>
3. kernel 31×31 ที่แยกได้ลดการคูณจากเท่าไรเหลือเท่าไรต่อ pixel
   <details><summary>เฉลย</summary>

   961 → 62
   </details>
4. ทำไมต้องเบลอก่อน subsample
   <details><summary>เฉลย</summary>

   ตัดความถี่ที่เก็บไม่ได้ ไม่ให้เกิด aliasing
   </details>
5. kernel ผลรวม 0 ให้ค่าอะไรในบริเวณเรียบ
   <details><summary>เฉลย</summary>

   0
   </details>

## อ้างอิง
- Szeliski (2022) §3.2, §3.4, §3.5
- Gonzalez & Woods §4.2, §4.8
- OpenCV, NumPy, SciPy Documentation
