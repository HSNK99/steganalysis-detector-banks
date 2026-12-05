# A — Executed scientific workflow (methodological representation)

```mermaid
flowchart TD
 A["BOSSBase 1.01  •  0.4 bpp"] --> B["Training 7,000 identities"]
 A --> C["Validation 1,500 identities"]
 C --> D["Fit 1,200 identities"]
 C --> E["Calibration 300 identities"]
 B --> F["Freeze three independently trained 5-detector banks"]
 D --> G["Fit bank-specific decision models on validation"]
 E --> H["Set validation-only candidate/decision thresholds"]
 F --> I["BOSSBase Test: 1,500 identities"]
 F --> J["BOWS2 frozen external transfer: 10,000 identities"]
 I --> K["Reference / W4 / Enhanced responses evaluated separately"]
 J --> K
 G --> L["Frozen Logistic / Interval Rule separately per bank"]
 H --> L
 K --> L
 L --> M["Complete ranking + candidate set + metric evaluation"]
 M --> N["Archived paper results"]
```

**Rendering note:** Three banks are evaluated in *parallel as alternatives*, not fused to form an inter-bank predictor. The schematic summarises the **executed research as documented**, not a claim of freshly rerunning original training. Frozen per-bank response vectors each contain five detector outputs, corresponding to WOW, S-UNIWARD, HILL, HUGO and MiPOD. D4 test-time averaging is applied at frozen detector inference; replay begins **after** that step.

**Secondary three-state analysis**, if discussed, is downstream/parallel and must not be drawn as an obligatory gate preceding the ranking and candidate-set decision.

## Model definition files

- `02_Frozen_Bank_Definitions/01_Reference/reference_model.py` — fixed-filter model.
- `02_Frozen_Bank_Definitions/02_W4_Detail_Preserving/w4_model.py` — detail-preserving model.
- `02_Frozen_Bank_Definitions/03_Enhanced_Hybrid_Filter/enhanced_model.py` — hybrid-filter model.

These files are byte-for-byte copied from the previously audited frozen-extraction source package; preserved SHA-256 digests appear in `verification/SOURCE_FILES.csv`.

**Training caveats:** For W4 the recovered definition-source program carries a different historical default (0.2 bpp / E3), whereas the final bank specifications are W4_BASELINE / 0.4 bpp. The Enhanced definition source defaults to WOW-only training. Stored notebooks contain matching final frozen checkpoint digests, but full per-detector historical run reconstruction is not complete. These facts must not be concealed by editing source defaults.
