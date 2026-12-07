// Publication-grade vector PDF figure renderer for the 4-page IEEE CAL manuscript
// ("Cluster-Shared SME on Apple M5 Pro: Concurrency, Thread Placement, and Placement-Aware Claiming").
// Built and invoked by scripts/generate_cal_figures.py; renders exact 518 pt (\textwidth)
// multi-panel vector PDFs using macOS CoreGraphics + CoreText.

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <AppKit/AppKit.h>
#include <math.h>

static const uint32_t COL_NAVY      = 0x0B4F8A;
static const uint32_t COL_VERMILION = 0xC24521;
static const uint32_t COL_PURPLE    = 0x6B46A3;
static const uint32_t COL_TEAL      = 0x0E7A78;
static const uint32_t COL_AMBER     = 0xD07D00;
static const uint32_t COL_CREAM     = 0xFDF5E6;
static const uint32_t COL_INK       = 0x1A202C;
static const uint32_t COL_SLATE     = 0x4A5568;
static const uint32_t COL_GRID      = 0xDFE6EE;
static const uint32_t COL_AXIS      = 0x2D3748;
static const uint32_t COL_CODEBDR   = 0xD0D8E2;

static CGColorRef colorHex(uint32_t hex, CGFloat alpha) {
    return CGColorCreateGenericRGB(((hex >> 16) & 0xFF) / 255.0,
                                   ((hex >> 8) & 0xFF) / 255.0,
                                   (hex & 0xFF) / 255.0, alpha);
}

static NSColor *nsColorHex(uint32_t hex, CGFloat alpha) {
    return [NSColor colorWithCalibratedRed:((hex >> 16) & 0xFF) / 255.0
                                     green:((hex >> 8) & 0xFF) / 255.0
                                      blue:(hex & 0xFF) / 255.0
                                     alpha:alpha];
}

static NSFont *fontNamed(NSString *name, CGFloat size) {
    NSFont *f = [NSFont fontWithName:name size:size];
    return f ? f : [NSFont systemFontOfSize:size];
}

static CGSize measureString(NSString *str, NSFont *font) {
    NSAttributedString *as = [[NSAttributedString alloc] initWithString:str attributes:@{NSFontAttributeName: font}];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);
    CGFloat asc = 0, desc = 0, lead = 0;
    double w = CTLineGetTypographicBounds(line, &asc, &desc, &lead);
    CFRelease(line);
    return CGSizeMake(w, asc + desc);
}

static void drawText(CGContextRef ctx, NSString *str, CGFloat x, CGFloat y,
                     NSFont *font, uint32_t hex, CGFloat alpha,
                     int hAlign, BOOL vCenter, CGFloat angleDeg) {
    if (!str || str.length == 0) return;
    NSDictionary *attrs = @{
        NSFontAttributeName: font,
        NSForegroundColorAttributeName: nsColorHex(hex, alpha),
    };
    NSAttributedString *as = [[NSAttributedString alloc] initWithString:str attributes:attrs];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);
    CGFloat asc = 0, desc = 0, lead = 0;
    double w = CTLineGetTypographicBounds(line, &asc, &desc, &lead);
    CGContextSaveGState(ctx);
    CGContextTranslateCTM(ctx, x, y);
    if (angleDeg != 0.0) CGContextRotateCTM(ctx, angleDeg * M_PI / 180.0);
    CGFloat dx = (hAlign == 1) ? -w / 2.0 : (hAlign == 2 ? -w : 0.0);
    CGFloat dy = vCenter ? -(asc - desc) / 2.0 : 0.0;
    CGContextSetTextPosition(ctx, dx, dy);
    CTLineDraw(line, ctx);
    CGContextRestoreGState(ctx);
    CFRelease(line);
}

static void drawLineSeg(CGContextRef ctx, CGFloat x1, CGFloat y1, CGFloat x2, CGFloat y2,
                        uint32_t hex, CGFloat alpha, CGFloat lw, BOOL dashed) {
    CGContextSaveGState(ctx);
    CGColorRef col = colorHex(hex, alpha);
    CGContextSetStrokeColorWithColor(ctx, col);
    CGContextSetLineWidth(ctx, lw);
    if (dashed) {
        CGFloat pat[2] = {3.0, 2.2};
        CGContextSetLineDash(ctx, 0, pat, 2);
    }
    CGContextMoveToPoint(ctx, x1, y1);
    CGContextAddLineToPoint(ctx, x2, y2);
    CGContextStrokePath(ctx);
    CGColorRelease(col);
    CGContextRestoreGState(ctx);
}

static void fillRectHex(CGContextRef ctx, CGRect r, uint32_t hex, CGFloat alpha) {
    CGContextSaveGState(ctx);
    CGColorRef col = colorHex(hex, alpha);
    CGContextSetFillColorWithColor(ctx, col);
    CGContextFillRect(ctx, r);
    CGColorRelease(col);
    CGContextRestoreGState(ctx);
}

static void strokeRectHex(CGContextRef ctx, CGRect r, uint32_t hex, CGFloat alpha, CGFloat lw) {
    CGContextSaveGState(ctx);
    CGColorRef col = colorHex(hex, alpha);
    CGContextSetStrokeColorWithColor(ctx, col);
    CGContextSetLineWidth(ctx, lw);
    CGContextStrokeRect(ctx, r);
    CGColorRelease(col);
    CGContextRestoreGState(ctx);
}

static void strokeDashedRectHex(CGContextRef ctx, CGRect r, uint32_t hex, CGFloat alpha, CGFloat lw) {
    CGContextSaveGState(ctx);
    CGColorRef col = colorHex(hex, alpha);
    CGContextSetStrokeColorWithColor(ctx, col);
    CGContextSetLineWidth(ctx, lw);
    CGFloat pat[2] = {3.0, 2.0};
    CGContextSetLineDash(ctx, 0, pat, 2);
    CGContextStrokeRect(ctx, r);
    CGColorRelease(col);
    CGContextRestoreGState(ctx);
}

static void fillCircle(CGContextRef ctx, CGFloat cx, CGFloat cy, CGFloat rad, uint32_t hex, CGFloat alpha) {
    CGContextSaveGState(ctx);
    CGColorRef col = colorHex(hex, alpha);
    CGContextSetFillColorWithColor(ctx, col);
    CGContextFillEllipseInRect(ctx, CGRectMake(cx - rad, cy - rad, rad * 2, rad * 2));
    CGColorRelease(col);
    CGContextRestoreGState(ctx);
}

static NSString *fmtCommaInt(double v) {
    long long iv = llround(v);
    NSNumberFormatter *nf = [[NSNumberFormatter alloc] init];
    nf.numberStyle = NSNumberFormatterDecimalStyle;
    nf.groupingSeparator = @",";
    return [nf stringFromNumber:@(iv)];
}

static NSString *fmtCommaDec1(double v) {
    NSNumberFormatter *nf = [[NSNumberFormatter alloc] init];
    nf.numberStyle = NSNumberFormatterDecimalStyle;
    nf.groupingSeparator = @",";
    nf.minimumFractionDigits = 1;
    nf.maximumFractionDigits = 1;
    return [nf stringFromNumber:@(v)];
}

// ============================================================================
// FIGURE 1 (518 x 154 pt): (a) FP64 Scaling  (b) FP32 Scaling  (c) 3-Regime Fractions
// ============================================================================
static void renderFig1(NSDictionary *data, NSString *outPath) {
    const CGFloat W = 518.0, H = 154.0;
    CGRect box = CGRectMake(0, 0, W, H);
    CGContextRef ctx = CGPDFContextCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:outPath], &box, NULL);
    CGPDFContextBeginPage(ctx, NULL);
    fillRectHex(ctx, box, 0xFFFFFF, 1.0);

    NSFont *fTitle = fontNamed(@"HelveticaNeue-Bold", 7.6);
    NSFont *fAxis  = fontNamed(@"HelveticaNeue", 6.9);
    NSFont *fTick  = fontNamed(@"HelveticaNeue", 6.4);
    NSFont *fAnnot = fontNamed(@"HelveticaNeue-Bold", 6.0);
    NSFont *fReg   = fontNamed(@"HelveticaNeue-Medium", 5.8);
    NSFont *fLeg   = fontNamed(@"HelveticaNeue", 6.0);

    NSArray *panels = @[
        @{@"key": @"FP64", @"title": @"(a) FP64 Scaling (NEON > SME at n=14)",
          @"ymax": @1160.0, @"yticks": @[@0, @250, @500, @750, @1000],
          @"ylabel": @"Throughput (GFLOP/s)"},
        @{@"key": @"FP32", @"title": @"(b) FP32 Scaling (SME > NEON)",
          @"ymax": @3650.0, @"yticks": @[@0, @1000, @2000, @3000],
          @"ylabel": @""}
    ];

    CGFloat plotY = 23.0, plotH = 112.0, plotW = 136.0;
    CGFloat xs[2] = {37.0, 200.0};

    for (int p = 0; p < 2; ++p) {
        NSDictionary *cfg = panels[p];
        NSDictionary *pdata = data[@"fig1"][cfg[@"key"]];
        CGFloat x0 = xs[p], y0 = plotY;
        double ymax = [cfg[@"ymax"] doubleValue];

        CGFloat (^mapX)(double) = ^CGFloat(double n) { return x0 + (n - 0.5) / 18.0 * plotW; };
        CGFloat (^mapY)(double) = ^CGFloat(double v) { return y0 + (v / ymax) * plotH; };

        fillRectHex(ctx, CGRectMake(mapX(6.5), y0, mapX(12.5) - mapX(6.5), plotH), COL_CREAM, 0.85);

        for (NSNumber *yt in cfg[@"yticks"]) {
            double v = yt.doubleValue;
            CGFloat yy = mapY(v);
            if (v > 0) drawLineSeg(ctx, x0, yy, x0 + plotW, yy, COL_GRID, 0.9, 0.5, YES);
            drawLineSeg(ctx, x0 - 2.0, yy, x0, yy, COL_AXIS, 1.0, 0.65, NO);
            drawText(ctx, fmtCommaInt(v), x0 - 3.6, yy, fTick, COL_AXIS, 1.0, 2, YES, 0);
        }

        double r1 = [pdata[@"r1"] doubleValue], r2 = [pdata[@"r2"] doubleValue], r3 = [pdata[@"r3"] doubleValue];
        drawLineSeg(ctx, x0, mapY(r1), x0 + plotW, mapY(r1), COL_NAVY, 0.24, 0.5, YES);
        drawLineSeg(ctx, x0, mapY(r2), x0 + plotW, mapY(r2), COL_NAVY, 0.24, 0.5, YES);
        drawLineSeg(ctx, x0, mapY(r3), x0 + plotW, mapY(r3), COL_NAVY, 0.24, 0.5, YES);

        drawLineSeg(ctx, mapX(6.5), y0, mapX(6.5), y0 + plotH, COL_SLATE, 0.6, 0.65, NO);
        drawLineSeg(ctx, mapX(12.5), y0, mapX(12.5), y0 + plotH, COL_SLATE, 0.6, 0.65, NO);

        drawText(ctx, @"\u22646: P-pack", (mapX(0.5) + mapX(6.5)) / 2.0, y0 + plotH - 6.8, fReg, COL_SLATE, 1.0, 1, YES, 0);
        drawText(ctx, @"7\u201312: 2c", (mapX(6.5) + mapX(12.5)) / 2.0, y0 + plotH - 6.8, fReg, 0x9A5B00, 1.0, 1, YES, 0);
        drawText(ctx, @"\u226513: 3c", (mapX(12.5) + mapX(18.5)) / 2.0, y0 + plotH - 6.8, fReg, COL_TEAL, 1.0, 1, YES, 0);

        NSArray *smeRows = pdata[@"sme"];
        NSArray *neonRows = pdata[@"neon"];

        // SME IQR shading
        CGContextSaveGState(ctx);
        CGColorRef bandCol = colorHex(COL_NAVY, 0.14);
        CGContextSetFillColorWithColor(ctx, bandCol);
        CGContextBeginPath(ctx);
        for (int i = 0; i < 18; ++i) {
            CGFloat px = mapX(i + 1), py = mapY([smeRows[i][@"q3"] doubleValue]);
            if (i == 0) CGContextMoveToPoint(ctx, px, py); else CGContextAddLineToPoint(ctx, px, py);
        }
        for (int i = 17; i >= 0; --i) {
            CGContextAddLineToPoint(ctx, mapX(i + 1), mapY([smeRows[i][@"q1"] doubleValue]));
        }
        CGContextClosePath(ctx);
        CGContextFillPath(ctx);
        CGColorRelease(bandCol);
        CGContextRestoreGState(ctx);

        for (int i = 0; i < 18; ++i) {
            CGFloat px = mapX(i + 1);
            for (NSNumber *pt in smeRows[i][@"pts"]) {
                fillCircle(ctx, px, mapY(pt.doubleValue), 1.1, COL_NAVY, 0.28);
            }
        }

        for (int b = 0; b < 2; ++b) {
            NSArray *rows = (b == 0) ? smeRows : neonRows;
            uint32_t col = (b == 0) ? COL_NAVY : COL_VERMILION;
            CGContextSaveGState(ctx);
            CGColorRef sc = colorHex(col, 1.0);
            CGContextSetStrokeColorWithColor(ctx, sc);
            CGContextSetLineWidth(ctx, 1.25);
            CGContextBeginPath(ctx);
            for (int i = 0; i < 18; ++i) {
                CGFloat px = mapX(i + 1), py = mapY([rows[i][@"med"] doubleValue]);
                if (i == 0) CGContextMoveToPoint(ctx, px, py); else CGContextAddLineToPoint(ctx, px, py);
            }
            CGContextStrokePath(ctx);
            CGColorRelease(sc);
            CGContextRestoreGState(ctx);
            for (int i = 0; i < 18; ++i) {
                fillCircle(ctx, mapX(i + 1), mapY([rows[i][@"med"] doubleValue]), 1.6, col, 1.0);
            }
        }

        // Highlight n=12 -> 13 (+19.8% / +19.7%) cliff cleanly in open whitespace
        double y12 = [smeRows[11][@"med"] doubleValue];
        double y13 = [smeRows[12][@"med"] doubleValue];
        NSString *cliffLbl = [NSString stringWithFormat:@"+%.1f%%", (y13 / y12 - 1.0) * 100.0];
        drawLineSeg(ctx, mapX(12.0), mapY(y12), mapX(13.0), mapY(y13), COL_TEAL, 0.95, 1.7, NO);
        if (p == 0) {
            fillCircle(ctx, mapX(14), mapY([pdata[@"crossover_y"] doubleValue]), 3.0, COL_VERMILION, 0.28);
            drawText(ctx, @"n=14", mapX(14.0), mapY([pdata[@"crossover_y"] doubleValue]) + 9.5, fAnnot, COL_VERMILION, 1.0, 1, YES, 0);
            CGRect cPill = CGRectMake(mapX(13.3), mapY(y12) - 12.5, 27.0, 9.0);
            fillRectHex(ctx, cPill, 0xFFFFFF, 0.92);
            strokeRectHex(ctx, cPill, COL_TEAL, 0.85, 0.55);
            drawText(ctx, cliffLbl, CGRectGetMidX(cPill), CGRectGetMidY(cPill), fAnnot, COL_TEAL, 1.0, 1, YES, 0);
            drawLineSeg(ctx, CGRectGetMinX(cPill), CGRectGetMidY(cPill), mapX(12.45), mapY((y12 + y13) / 2.0) - 2.0, COL_TEAL, 0.85, 0.65, NO);
            drawText(ctx, @"1c", mapX(1.7), mapY(r1) - 8.0, fAnnot, COL_NAVY, 1.0, 1, YES, 0);
            drawText(ctx, @"3c", mapX(2.6), mapY(r3) + 6.0, fAnnot, COL_NAVY, 1.0, 1, YES, 0);
        } else {
            CGRect cPill = CGRectMake(mapX(12.6), mapY(y12) - 18.0, 27.0, 9.0);
            fillRectHex(ctx, cPill, 0xFFFFFF, 0.92);
            strokeRectHex(ctx, cPill, COL_TEAL, 0.85, 0.55);
            drawText(ctx, cliffLbl, CGRectGetMidX(cPill), CGRectGetMidY(cPill), fAnnot, COL_TEAL, 1.0, 1, YES, 0);
            drawLineSeg(ctx, CGRectGetMinX(cPill) + 4.0, CGRectGetMaxY(cPill), mapX(12.5), mapY((y12 + y13) / 2.0) - 2.0, COL_TEAL, 0.85, 0.65, NO);
            drawText(ctx, @"1c", mapX(1.7), mapY(r1) - 8.0, fAnnot, COL_NAVY, 1.0, 1, YES, 0);
            drawText(ctx, @"3c", mapX(15.8), mapY(r3) - 7.5, fAnnot, COL_NAVY, 1.0, 1, YES, 0);
        }

        drawLineSeg(ctx, x0, y0, x0, y0 + plotH, COL_AXIS, 1.0, 0.75, NO);
        drawLineSeg(ctx, x0, y0, x0 + plotW, y0, COL_AXIS, 1.0, 0.75, NO);
        for (NSNumber *xt in @[@1, @6, @12, @14, @18]) {
            CGFloat px = mapX(xt.doubleValue);
            drawLineSeg(ctx, px, y0 - 2.0, px, y0, COL_AXIS, 1.0, 0.6, NO);
            drawText(ctx, xt.stringValue, px, y0 - 7.5, fTick, COL_AXIS, 1.0, 1, YES, 0);
        }

        CGRect legBox = CGRectMake(x0 + plotW - 60.0, y0 + 4.5, 56.5, 22.0);
        fillRectHex(ctx, legBox, 0xFFFFFF, 0.94);
        strokeRectHex(ctx, legBox, COL_CODEBDR, 1.0, 0.55);
        drawLineSeg(ctx, legBox.origin.x + 3.5, legBox.origin.y + 15.5, legBox.origin.x + 12.5, legBox.origin.y + 15.5, COL_NAVY, 1.0, 1.25, NO);
        fillCircle(ctx, legBox.origin.x + 8.0, legBox.origin.y + 15.5, 1.5, COL_NAVY, 1.0);
        drawText(ctx, @"SME", legBox.origin.x + 15.5, legBox.origin.y + 15.5, fLeg, COL_INK, 1.0, 0, YES, 0);
        drawLineSeg(ctx, legBox.origin.x + 3.5, legBox.origin.y + 6.5, legBox.origin.x + 12.5, legBox.origin.y + 6.5, COL_VERMILION, 1.0, 1.25, NO);
        fillCircle(ctx, legBox.origin.x + 8.0, legBox.origin.y + 6.5, 1.5, COL_VERMILION, 1.0);
        drawText(ctx, @"NEON (k=20)", legBox.origin.x + 15.5, legBox.origin.y + 6.5, fLeg, COL_INK, 1.0, 0, YES, 0);

        drawText(ctx, cfg[@"title"], x0 + plotW / 2.0, y0 + plotH + 8.5, fTitle, COL_INK, 1.0, 1, YES, 0);
        drawText(ctx, @"UI Worker Threads (n)", x0 + plotW / 2.0, 7.0, fAxis, COL_INK, 1.0, 1, YES, 0);
        if ([cfg[@"ylabel"] length] > 0) {
            drawText(ctx, cfg[@"ylabel"], 9.5, y0 + plotH / 2.0, fAxis, COL_INK, 1.0, 1, YES, 90.0);
        }
    }

    // ---- Panel (c): Pure-SME Cluster-Occupancy Regimes (20 trials/n) ----
    CGFloat rx0 = 371.0, ry0 = plotY, rw = 141.0, rh = 100.0;
    CGFloat (^rX)(double) = ^CGFloat(double n) { return rx0 + (n - 0.5) / 18.0 * rw; };
    CGFloat (^rY)(double) = ^CGFloat(double f) { return ry0 + f * rh; };

    for (int pct = 0; pct <= 100; pct += 25) {
        CGFloat yy = rY(pct / 100.0);
        if (pct > 0) drawLineSeg(ctx, rx0, yy, rx0 + rw, yy, COL_GRID, 0.9, 0.5, YES);
        drawLineSeg(ctx, rx0 - 2.0, yy, rx0, yy, COL_AXIS, 1.0, 0.6, NO);
        drawText(ctx, [NSString stringWithFormat:@"%d%%", pct], rx0 - 3.6, yy, fTick, COL_AXIS, 1.0, 2, YES, 0);
    }

    NSArray *phases = data[@"fig1"][@"phases"];
    CGFloat barW = (rw / 18.0) * 0.72;
    for (int i = 0; i < 18; ++i) {
        NSDictionary *row = phases[i];
        double f3 = [row[@"f3"] doubleValue], f2 = [row[@"f2"] doubleValue], f1 = [row[@"f1"] doubleValue];
        CGFloat cx = rX(i + 1), curY = ry0;
        if (f3 > 0) { CGFloat h = f3 * rh; fillRectHex(ctx, CGRectMake(cx - barW / 2.0, curY, barW, h), COL_TEAL, 0.90); curY += h; }
        if (f2 > 0) { CGFloat h = f2 * rh; fillRectHex(ctx, CGRectMake(cx - barW / 2.0, curY, barW, h), COL_AMBER, 0.88); curY += h; }
        if (f1 > 0) { CGFloat h = f1 * rh; fillRectHex(ctx, CGRectMake(cx - barW / 2.0, curY, barW, h), COL_VERMILION, 0.88); }
    }
    drawLineSeg(ctx, rX(6.5), ry0, rX(6.5), ry0 + rh, COL_INK, 0.75, 0.75, YES);
    drawLineSeg(ctx, rX(12.5), ry0, rX(12.5), ry0 + rh, COL_INK, 0.75, 0.75, YES);

    CGRect callBox = CGRectMake(rX(6.9), rY(0.81), 41.0, 11.0);
    fillRectHex(ctx, callBox, 0xFFFFFF, 0.95);
    strokeRectHex(ctx, callBox, COL_AMBER, 0.9, 0.7);
    drawText(ctx, @"n=12: 2c", CGRectGetMidX(callBox), CGRectGetMidY(callBox), fAnnot, 0x9A5B00, 1.0, 1, YES, 0);
    drawLineSeg(ctx, CGRectGetMaxX(callBox), CGRectGetMidY(callBox), rX(12.0) - barW / 2.0 - 0.8, CGRectGetMidY(callBox), 0x9A5B00, 0.9, 0.75, NO);

    CGFloat legY = ry0 + rh + 6.5;
    NSArray *legItems = @[
        @{@"col": @(COL_VERMILION), @"lbl": @"1c (P)",   @"x": @(rx0 + 2.0)},
        @{@"col": @(COL_AMBER),     @"lbl": @"2c (P+M)", @"x": @(rx0 + 44.0)},
        @{@"col": @(COL_TEAL),      @"lbl": @"3c (P+2M)",@"x": @(rx0 + 92.0)},
    ];
    for (NSDictionary *li in legItems) {
        CGFloat lx = [li[@"x"] doubleValue];
        fillRectHex(ctx, CGRectMake(lx, legY - 2.4, 5.5, 4.8), [li[@"col"] unsignedIntValue], 0.9);
        drawText(ctx, li[@"lbl"], lx + 7.5, legY, fLeg, COL_INK, 1.0, 0, YES, 0);
    }

    drawLineSeg(ctx, rx0, ry0, rx0, ry0 + rh, COL_AXIS, 1.0, 0.75, NO);
    drawLineSeg(ctx, rx0, ry0, rx0 + rw, ry0, COL_AXIS, 1.0, 0.75, NO);
    for (NSNumber *xt in @[@1, @6, @12, @18]) {
        CGFloat px = rX(xt.doubleValue);
        drawLineSeg(ctx, px, ry0 - 2.0, px, ry0, COL_AXIS, 1.0, 0.6, NO);
        drawText(ctx, xt.stringValue, px, ry0 - 7.5, fTick, COL_AXIS, 1.0, 1, YES, 0);
    }
    drawText(ctx, @"(c) Pure-SME Occupancy Regimes", rx0 + rw / 2.0, ry0 + rh + 16.5, fTitle, COL_INK, 1.0, 1, YES, 0);
    drawText(ctx, @"UI SME Workers (n)", rx0 + rw / 2.0, 7.0, fAxis, COL_INK, 1.0, 1, YES, 0);
    drawText(ctx, @"Trial Share (%)", rx0 - 25.0, ry0 + rh / 2.0, fAxis, COL_INK, 1.0, 1, YES, 90.0);

    CGPDFContextEndPage(ctx);
    CGPDFContextClose(ctx);
    CGContextRelease(ctx);
}

// ============================================================================
// FIGURE 2 (518 x 154 pt): (a) FP64 Hybrid  (b) FP32 Hybrid  (c) 60s Sustained Stability
// ============================================================================
static void renderFig2(NSDictionary *data, NSString *outPath) {
    const CGFloat W = 518.0, H = 154.0;
    CGRect box = CGRectMake(0, 0, W, H);
    CGContextRef ctx = CGPDFContextCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:outPath], &box, NULL);
    CGPDFContextBeginPage(ctx, NULL);
    fillRectHex(ctx, box, 0xFFFFFF, 1.0);

    NSFont *fTitle = fontNamed(@"HelveticaNeue-Bold", 7.6);
    NSFont *fAxis  = fontNamed(@"HelveticaNeue", 6.9);
    NSFont *fTick  = fontNamed(@"HelveticaNeue", 6.4);
    NSFont *fAnnot = fontNamed(@"HelveticaNeue-Bold", 5.9);
    NSFont *fLeg   = fontNamed(@"HelveticaNeue", 5.8);

    NSArray *panels = @[
        @{@"key": @"FP64", @"title": @"(a) FP64 Hybrid (Peak: 4+14)",
          @"ymax": @1980.0, @"yticks": @[@0, @400, @800, @1200, @1600],
          @"ylabel": @"Throughput (GFLOP/s)"},
        @{@"key": @"FP32", @"title": @"(b) FP32 Hybrid (Peak: 6+12)",
          @"ymax": @5700.0, @"yticks": @[@0, @1000, @2000, @3000, @4000, @5000],
          @"ylabel": @""}
    ];

    CGFloat plotY = 23.0, plotH = 112.0, plotW = 138.0;
    CGFloat xs[2] = {38.0, 204.0};

    for (int p = 0; p < 2; ++p) {
        NSDictionary *cfg = panels[p];
        NSDictionary *hdata = data[@"fig2"][@"hybrid"][cfg[@"key"]];
        CGFloat x0 = xs[p], y0 = plotY;
        double ymax = [cfg[@"ymax"] doubleValue];

        CGFloat (^mapX)(double) = ^CGFloat(double k) { return x0 + (k + 0.65) / 8.7 * plotW; };
        CGFloat (^mapY)(double) = ^CGFloat(double v) { return y0 + (v / ymax) * plotH; };

        for (NSNumber *yt in cfg[@"yticks"]) {
            double v = yt.doubleValue;
            CGFloat yy = mapY(v);
            if (v > 0) drawLineSeg(ctx, x0, yy, x0 + plotW, yy, COL_GRID, 0.9, 0.5, YES);
            drawLineSeg(ctx, x0 - 2.0, yy, x0, yy, COL_AXIS, 1.0, 0.6, NO);
            drawText(ctx, fmtCommaInt(v), x0 - 3.6, yy, fTick, COL_AXIS, 1.0, 2, YES, 0);
        }

        CGFloat barW = 10.0;
        for (NSDictionary *bar in hdata[@"bars"]) {
            int k = [bar[@"k"] intValue];
            double tot = [bar[@"total_med"] doubleValue];
            double q1  = [bar[@"total_q1"] doubleValue];
            double q3  = [bar[@"total_q3"] doubleValue];
            double neonPart = [bar[@"neon_scaled"] doubleValue];
            double smePart  = tot - neonPart;
            CGFloat cx = mapX(k), yN = mapY(neonPart), yT = mapY(tot);
            if (neonPart > 0) fillRectHex(ctx, CGRectMake(cx - barW / 2.0, y0, barW, yN - y0), COL_VERMILION, 0.85);
            if (smePart > 0)  fillRectHex(ctx, CGRectMake(cx - barW / 2.0, yN, barW, yT - yN), COL_NAVY, 0.88);
            CGFloat yQ1 = mapY(q1), yQ3 = mapY(q3);
            drawLineSeg(ctx, cx, yQ1, cx, yQ3, COL_INK, 0.95, 0.8, NO);
            drawLineSeg(ctx, cx - 2.0, yQ1, cx + 2.0, yQ1, COL_INK, 0.95, 0.8, NO);
            drawLineSeg(ctx, cx - 2.0, yQ3, cx + 2.0, yQ3, COL_INK, 0.95, 0.8, NO);
        }

        double pinned = [hdata[@"pinned_ceiling"] doubleValue];
        CGFloat yPin = mapY(pinned);
        drawLineSeg(ctx, x0, yPin, x0 + plotW, yPin, COL_TEAL, 0.95, 1.05, YES);
        drawText(ctx, [NSString stringWithFormat:@"Pinned 3+15 (%@)", fmtCommaDec1(pinned)],
                 x0 + plotW - 1.5, yPin + 5.5, fAnnot, COL_TEAL, 1.0, 2, YES, 0);

        if (p == 0 && hdata[@"psme_17neon"]) {
            double p17 = [hdata[@"psme_17neon"] doubleValue];
            CGFloat y17 = mapY(p17);
            drawLineSeg(ctx, x0, y17, x0 + plotW, y17, COL_PURPLE, 0.72, 0.8, YES);
            drawText(ctx, [NSString stringWithFormat:@"1P+17N (%@)", fmtCommaDec1(p17)],
                     x0 + 2.5, y17 + 5.2, fAnnot, COL_PURPLE, 1.0, 0, YES, 0);
        }

        NSArray *curve = hdata[@"curve"];
        CGContextSaveGState(ctx);
        CGColorRef mc = colorHex(COL_AMBER, 1.0);
        CGContextSetStrokeColorWithColor(ctx, mc);
        CGContextSetLineWidth(ctx, 1.4);
        CGContextBeginPath(ctx);
        int maxC = MIN((int)curve.count, 8);
        for (int i = 0; i < maxC; ++i) {
            CGFloat px = mapX(i), py = mapY([curve[i] doubleValue]);
            if (i == 0) CGContextMoveToPoint(ctx, px, py); else CGContextAddLineToPoint(ctx, px, py);
        }
        CGContextStrokePath(ctx);
        CGColorRelease(mc);
        CGContextRestoreGState(ctx);
        for (int i = 0; i < maxC; ++i) {
            CGFloat px = mapX(i), py = mapY([curve[i] doubleValue]);
            fillCircle(ctx, px, py, 1.8, 0xFFFFFF, 1.0);
            fillCircle(ctx, px, py, 1.3, COL_AMBER, 1.0);
        }

        int bestK = [hdata[@"best_k"] intValue];
        double bestObs = [hdata[@"best_obs"] doubleValue];
        double deficitPct = (1.0 - bestObs / pinned) * 100.0;
        CGFloat bx = mapX(bestK) + 6.5, yB = mapY(bestObs);
        drawLineSeg(ctx, bx, yB, bx, yPin, COL_TEAL, 0.9, 0.8, NO);
        drawLineSeg(ctx, bx - 1.8, yB, bx + 1.8, yB, COL_TEAL, 0.9, 0.8, NO);
        drawLineSeg(ctx, bx - 1.8, yPin, bx + 1.8, yPin, COL_TEAL, 0.9, 0.8, NO);
        NSString *defStr = [NSString stringWithFormat:@"\u2212%.1f%%", deficitPct];
        CGFloat defW = measureString(defStr, fAnnot).width;
        CGFloat defY = (yB + yPin) / 2.0;
        CGFloat lblX = (bestK >= 6) ? (bx - defW - 4.0) : (bx + 2.2);
        fillRectHex(ctx, CGRectMake(lblX - 1.0, defY - 4.0, defW + 2.0, 8.0), 0xFFFFFF, 0.90);
        drawText(ctx, defStr, lblX, defY, fAnnot, COL_TEAL, 1.0, 0, YES, 0);

        drawLineSeg(ctx, x0, y0, x0, y0 + plotH, COL_AXIS, 1.0, 0.75, NO);
        drawLineSeg(ctx, x0, y0, x0 + plotW, y0, COL_AXIS, 1.0, 0.75, NO);
        for (int xt = 0; xt <= 7; ++xt) {
            CGFloat px = mapX(xt);
            drawLineSeg(ctx, px, y0 - 2.0, px, y0, COL_AXIS, 1.0, 0.6, NO);
            drawText(ctx, [NSString stringWithFormat:@"%d", xt], px, y0 - 7.5, fTick, COL_AXIS, 1.0, 1, YES, 0);
        }

        if (p == 1) {
            CGRect legBox = CGRectMake(x0 + 4.0, y0 + 4.5, 58.0, 29.0);
            fillRectHex(ctx, legBox, 0xFFFFFF, 0.94);
            strokeRectHex(ctx, legBox, COL_CODEBDR, 1.0, 0.55);
            fillRectHex(ctx, CGRectMake(legBox.origin.x + 3.5, legBox.origin.y + 20.5, 6.0, 4.5), COL_NAVY, 0.88);
            drawText(ctx, @"SME", legBox.origin.x + 12.0, legBox.origin.y + 22.7, fLeg, COL_INK, 1.0, 0, YES, 0);
            fillRectHex(ctx, CGRectMake(legBox.origin.x + 3.5, legBox.origin.y + 12.5, 6.0, 4.5), COL_VERMILION, 0.85);
            drawText(ctx, @"NEON", legBox.origin.x + 12.0, legBox.origin.y + 14.7, fLeg, COL_INK, 1.0, 0, YES, 0);
            drawLineSeg(ctx, legBox.origin.x + 3.5, legBox.origin.y + 6.0, legBox.origin.x + 9.5, legBox.origin.y + 6.0, COL_AMBER, 1.0, 1.3, NO);
            drawText(ctx, @"Eq. (3)", legBox.origin.x + 12.0, legBox.origin.y + 6.0, fLeg, COL_INK, 1.0, 0, YES, 0);
        }

        drawText(ctx, cfg[@"title"], x0 + plotW / 2.0, y0 + plotH + 8.5, fTitle, COL_INK, 1.0, 1, YES, 0);
        drawText(ctx, @"SME Workers k (of 18)", x0 + plotW / 2.0, 7.0, fAxis, COL_INK, 1.0, 1, YES, 0);
        if ([cfg[@"ylabel"] length] > 0) {
            drawText(ctx, cfg[@"ylabel"], 9.5, y0 + plotH / 2.0, fAxis, COL_INK, 1.0, 1, YES, 90.0);
        }
    }

    // ---- Panel (c): 60-Second Sustained Time Series (% of Initial 5 s Mean) ----
    CGFloat sx0 = 376.0, sy0 = plotY, sw = 136.0, sh = plotH;
    NSDictionary *sust = data[@"fig2"][@"sustained"];
    double ymin = [sust[@"ymin"] doubleValue];
    double ymax = [sust[@"ymax"] doubleValue];
    CGFloat (^sX)(double) = ^CGFloat(double t) { return sx0 + (t - 1.0) / 59.0 * sw; };
    CGFloat (^sY)(double) = ^CGFloat(double v) { return sy0 + (v - ymin) / (ymax - ymin) * sh; };

    for (NSNumber *yt in sust[@"yticks"]) {
        double v = yt.doubleValue;
        CGFloat yy = sY(v);
        drawLineSeg(ctx, sx0, yy, sx0 + sw, yy, COL_GRID, 0.9, 0.5, YES);
        drawLineSeg(ctx, sx0 - 2.0, yy, sx0, yy, COL_AXIS, 1.0, 0.6, NO);
        drawText(ctx, [NSString stringWithFormat:@"%.0f%%", v], sx0 - 3.6, yy, fTick, COL_AXIS, 1.0, 2, YES, 0);
    }
    drawLineSeg(ctx, sx0, sY(100.0), sx0 + sw, sY(100.0), COL_SLATE, 0.7, 0.7, YES);

    NSArray *series = sust[@"series"];
    uint32_t sCols[5] = {COL_NAVY, COL_TEAL, COL_VERMILION, COL_AMBER, COL_PURPLE};
    for (NSUInteger idx = 0; idx < series.count && idx < 5; ++idx) {
        NSArray *pts = series[idx][@"pct"];
        CGContextSaveGState(ctx);
        CGColorRef sc = colorHex(sCols[idx], 0.95);
        CGContextSetStrokeColorWithColor(ctx, sc);
        CGContextSetLineWidth(ctx, 1.05);
        CGContextBeginPath(ctx);
        for (NSUInteger t = 0; t < pts.count; ++t) {
            CGFloat px = sX((double)(t + 1));
            CGFloat py = sY([pts[t] doubleValue]);
            if (t == 0) CGContextMoveToPoint(ctx, px, py); else CGContextAddLineToPoint(ctx, px, py);
        }
        CGContextStrokePath(ctx);
        CGColorRelease(sc);
        CGContextRestoreGState(ctx);
    }

    drawLineSeg(ctx, sx0, sy0, sx0, sy0 + sh, COL_AXIS, 1.0, 0.75, NO);
    drawLineSeg(ctx, sx0, sy0, sx0 + sw, sy0, COL_AXIS, 1.0, 0.75, NO);
    for (NSNumber *xt in @[@1, @15, @30, @45, @60]) {
        CGFloat px = sX(xt.doubleValue);
        drawLineSeg(ctx, px, sy0 - 2.0, px, sy0, COL_AXIS, 1.0, 0.6, NO);
        drawText(ctx, xt.stringValue, px, sy0 - 7.5, fTick, COL_AXIS, 1.0, 1, YES, 0);
    }

    // Compact 2-column legend in the completely empty 90-95% bottom band (zero line overlap!)
    CGRect sLeg = CGRectMake(sx0 + 3.0, sy0 + 3.0, 130.0, 27.5);
    fillRectHex(ctx, sLeg, 0xFFFFFF, 0.94);
    strokeRectHex(ctx, sLeg, COL_CODEBDR, 1.0, 0.55);
    for (NSUInteger idx = 0; idx < series.count && idx < 5; ++idx) {
        NSUInteger col = (idx < 3) ? 0 : 1;
        NSUInteger row = (idx < 3) ? idx : (idx - 3);
        CGFloat lx = sLeg.origin.x + 3.5 + col * 66.0;
        CGFloat ly = sLeg.origin.y + sLeg.size.height - 5.2 - row * 8.4;
        drawLineSeg(ctx, lx, ly, lx + 7.5, ly, sCols[idx], 1.0, 1.2, NO);
        drawText(ctx, series[idx][@"label"], lx + 10.0, ly, fLeg, COL_INK, 1.0, 0, YES, 0);
    }

    drawText(ctx, @"(c) 60 s Sustained Stability", sx0 + sw / 2.0, sy0 + sh + 8.5, fTitle, COL_INK, 1.0, 1, YES, 0);
    drawText(ctx, @"Elapsed Time (s)", sx0 + sw / 2.0, 7.0, fAxis, COL_INK, 1.0, 1, YES, 0);
    drawText(ctx, @"% of 1\u20135 s Mean", sx0 - 25.5, sy0 + sh / 2.0, fAxis, COL_INK, 1.0, 1, YES, 90.0);

    CGPDFContextEndPage(ctx);
    CGPDFContextClose(ctx);
    CGContextRelease(ctx);
}

static void fillRoundedRectHex(CGContextRef ctx, CGRect r, CGFloat rad, uint32_t hex, CGFloat alpha) {
    CGContextSaveGState(ctx);
    CGColorRef col = colorHex(hex, alpha);
    CGContextSetFillColorWithColor(ctx, col);
    CGPathRef p = CGPathCreateWithRoundedRect(r, rad, rad, NULL);
    CGContextAddPath(ctx, p);
    CGContextFillPath(ctx);
    CGPathRelease(p);
    CGColorRelease(col);
    CGContextRestoreGState(ctx);
}

static void strokeRoundedRectHex(CGContextRef ctx, CGRect r, CGFloat rad, uint32_t hex, CGFloat alpha, CGFloat lw) {
    CGContextSaveGState(ctx);
    CGColorRef col = colorHex(hex, alpha);
    CGContextSetStrokeColorWithColor(ctx, col);
    CGContextSetLineWidth(ctx, lw);
    CGPathRef p = CGPathCreateWithRoundedRect(r, rad, rad, NULL);
    CGContextAddPath(ctx, p);
    CGContextStrokePath(ctx);
    CGPathRelease(p);
    CGColorRelease(col);
    CGContextRestoreGState(ctx);
}

static void fillTopRoundedRectHex(CGContextRef ctx, CGRect r, CGFloat rad, uint32_t hex, CGFloat alpha) {
    CGContextSaveGState(ctx);
    CGColorRef col = colorHex(hex, alpha);
    CGContextSetFillColorWithColor(ctx, col);
    CGFloat x0 = CGRectGetMinX(r), x1 = CGRectGetMaxX(r);
    CGFloat y0 = CGRectGetMinY(r), y1 = CGRectGetMaxY(r);
    CGContextBeginPath(ctx);
    CGContextMoveToPoint(ctx, x0, y0);
    CGContextAddLineToPoint(ctx, x1, y0);
    CGContextAddLineToPoint(ctx, x1, y1 - rad);
    CGContextAddArcToPoint(ctx, x1, y1, x1 - rad, y1, rad);
    CGContextAddLineToPoint(ctx, x0 + rad, y1);
    CGContextAddArcToPoint(ctx, x0, y1, x0, y1 - rad, rad);
    CGContextClosePath(ctx);
    CGContextFillPath(ctx);
    CGColorRelease(col);
    CGContextRestoreGState(ctx);
}

// ============================================================================
// CAL v2 FIGURE 1 (252 x 142 pt, single-column): M5 Pro 6+6+6 Cluster Topology
// ============================================================================
static void renderTopologyFig(NSDictionary *data, NSString *outPath) {
    const CGFloat W = 252.0, H = 142.0;
    CGRect box = CGRectMake(0, 0, W, H);
    CGContextRef ctx = CGPDFContextCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:outPath], &box, NULL);
    CGPDFContextBeginPage(ctx, NULL);
    fillRectHex(ctx, box, 0xFFFFFF, 1.0);

    NSDictionary *td = data[@"topology"];
    NSFont *fHdr   = fontNamed(@"HelveticaNeue-Bold", 6.5);
    NSFont *fCore  = fontNamed(@"HelveticaNeue-Medium", 5.2);
    NSFont *fNeon1 = fontNamed(@"HelveticaNeue-Bold", 5.5);
    NSFont *fNeon2 = fontNamed(@"HelveticaNeue", 5.3);
    NSFont *fSmeH  = fontNamed(@"HelveticaNeue-Bold", 6.0);
    NSFont *fSmeR  = fontNamed(@"HelveticaNeue-Medium", 5.6);
    NSFont *fSmeG  = fontNamed(@"HelveticaNeue", 5.3);
    NSFont *fFoot  = fontNamed(@"HelveticaNeue", 5.2);

    NSArray *clusters = @[
        @{@"title": @"P Cluster (Cl. 2)",
          @"accent": @(COL_NAVY), @"bg": @(0xF5F8FC), @"coreBg": @(0xE8F1FA), @"smeBg": @(0xDCEAF8),
          @"corePrefix": @"P", @"coreBase": @0,
          @"neonHdr":  @"NEON (per core, 4-wide)",
          @"neonF64":  [NSString stringWithFormat:@"FP64: %.1f GF/s", [td[@"p_neon_fp64"] doubleValue]],
          @"neonF32":  [NSString stringWithFormat:@"FP32: %.1f GF/s", [td[@"p_neon_fp32"] doubleValue]],
          @"smeTitle": @"P-SME (shared)",
          @"smeRate":  @"1.00 FMOPA/cyc",
          @"smeF64":   [NSString stringWithFormat:@"FP64: %@ GF/s", fmtCommaDec1([td[@"p_sme_fp64"] doubleValue])],
          @"smeF32":   [NSString stringWithFormat:@"FP32: %@ GF/s", fmtCommaDec1([td[@"p_sme_fp32"] doubleValue])]},
        @{@"title": @"M0 Cluster (Cl. 0)",
          @"accent": @(COL_TEAL), @"bg": @(0xF4FAFA), @"coreBg": @(0xE6F4F3), @"smeBg": @(0xD6EEED),
          @"corePrefix": @"M", @"coreBase": @0,
          @"neonHdr":  @"NEON (per core, 3-wide)",
          @"neonF64":  [NSString stringWithFormat:@"FP64: %.1f GF/s", [td[@"m_neon_fp64"] doubleValue]],
          @"neonF32":  [NSString stringWithFormat:@"FP32: %.1f GF/s", [td[@"m_neon_fp32"] doubleValue]],
          @"smeTitle": @"M-SME (shared)",
          @"smeRate":  @"0.25 FMOPA/cyc",
          @"smeF64":   [NSString stringWithFormat:@"FP64: %@ GF/s", fmtCommaDec1([td[@"m_sme_fp64"] doubleValue])],
          @"smeF32":   [NSString stringWithFormat:@"FP32: %@ GF/s", fmtCommaDec1([td[@"m_sme_fp32"] doubleValue])]},
        @{@"title": @"M1 Cluster (Cl. 1)",
          @"accent": @(COL_TEAL), @"bg": @(0xF4FAFA), @"coreBg": @(0xE6F4F3), @"smeBg": @(0xD6EEED),
          @"corePrefix": @"M", @"coreBase": @6,
          @"neonHdr":  @"NEON (per core, 3-wide)",
          @"neonF64":  [NSString stringWithFormat:@"FP64: %.1f GF/s", [td[@"m_neon_fp64"] doubleValue]],
          @"neonF32":  [NSString stringWithFormat:@"FP32: %.1f GF/s", [td[@"m_neon_fp32"] doubleValue]],
          @"smeTitle": @"M-SME (shared)",
          @"smeRate":  @"0.25 FMOPA/cyc",
          @"smeF64":   [NSString stringWithFormat:@"FP64: %@ GF/s", fmtCommaDec1([td[@"m_sme_fp64"] doubleValue])],
          @"smeF32":   [NSString stringWithFormat:@"FP32: %@ GF/s", fmtCommaDec1([td[@"m_sme_fp32"] doubleValue])]}
    ];

    CGFloat marginX = 2.0, gapX = 6.0;
    CGFloat boxW = (W - 2.0 * marginX - 2.0 * gapX) / 3.0;
    CGFloat boxY = 13.0, boxH = 127.0, hdrH = 13.5;

    for (int i = 0; i < 3; ++i) {
        NSDictionary *cl = clusters[i];
        uint32_t acc = [cl[@"accent"] unsignedIntValue];
        CGFloat x0 = marginX + i * (boxW + gapX);
        CGRect outer = CGRectMake(x0, boxY, boxW, boxH);
        fillRoundedRectHex(ctx, outer, 3.5, [cl[@"bg"] unsignedIntValue], 1.0);
        fillTopRoundedRectHex(ctx, CGRectMake(x0, boxY + boxH - hdrH, boxW, hdrH), 3.5, acc, 0.94);
        strokeRoundedRectHex(ctx, outer, 3.5, acc, 0.65, 0.75);
        drawText(ctx, cl[@"title"], x0 + boxW / 2.0, boxY + boxH - hdrH / 2.0, fHdr, 0xFFFFFF, 1.0, 1, YES, 0);

        // 3x2 core grid (y = 104.1..123.3)
        CGFloat cW = 21.5, cH = 8.6, cGapX = 2.6, cGapY = 2.0;
        CGFloat gridW = 3.0 * cW + 2.0 * cGapX;
        CGFloat gx0 = x0 + (boxW - gridW) / 2.0;
        CGFloat topRowY = boxY + boxH - hdrH - 3.2 - cH;
        int base = [cl[@"coreBase"] intValue];
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 3; ++c) {
                CGFloat cx = gx0 + c * (cW + cGapX);
                CGFloat cy = topRowY - r * (cH + cGapY);
                CGRect cr = CGRectMake(cx, cy, cW, cH);
                fillRoundedRectHex(ctx, cr, 1.8, [cl[@"coreBg"] unsignedIntValue], 1.0);
                strokeRoundedRectHex(ctx, cr, 1.8, acc, 0.50, 0.55);
                NSString *lbl = [NSString stringWithFormat:@"%@%d", cl[@"corePrefix"], base + r * 3 + c];
                drawText(ctx, lbl, CGRectGetMidX(cr), CGRectGetMidY(cr), fCore, COL_INK, 1.0, 1, YES, 0);
            }
        }

        // NEON summary (clear space below cores)
        drawText(ctx, cl[@"neonHdr"], x0 + boxW / 2.0, 97.5, fNeon1, COL_INK, 1.0, 1, YES, 0);
        drawText(ctx, cl[@"neonF64"], x0 + boxW / 2.0, 89.8, fNeon2, COL_SLATE, 1.0, 1, YES, 0);
        drawText(ctx, cl[@"neonF32"], x0 + boxW / 2.0, 82.6, fNeon2, COL_SLATE, 1.0, 1, YES, 0);

        // Shared bus connector
        CGFloat busY = 76.5;
        drawLineSeg(ctx, x0 + 11.0, busY, x0 + boxW - 11.0, busY, acc, 0.55, 0.7, NO);
        drawLineSeg(ctx, x0 + boxW / 2.0, busY, x0 + boxW / 2.0, 72.0, acc, 0.75, 0.9, NO);

        // Shared SME unit box (y = 26.5..72.0, height = 45.5)
        CGRect smeBox = CGRectMake(x0 + 4.0, 26.5, boxW - 8.0, 45.5);
        fillRoundedRectHex(ctx, smeBox, 2.5, [cl[@"smeBg"] unsignedIntValue], 1.0);
        strokeRoundedRectHex(ctx, smeBox, 2.5, acc, 0.85, 0.8);
        drawText(ctx, cl[@"smeTitle"], CGRectGetMidX(smeBox), 65.5, fSmeH, acc, 1.0, 1, YES, 0);
        drawText(ctx, cl[@"smeRate"],  CGRectGetMidX(smeBox), 56.2, fSmeR, COL_INK, 1.0, 1, YES, 0);
        drawLineSeg(ctx, CGRectGetMinX(smeBox) + 6.0, 50.0, CGRectGetMaxX(smeBox) - 6.0, 50.0, acc, 0.28, 0.5, NO);
        drawText(ctx, cl[@"smeF64"],   CGRectGetMidX(smeBox), 43.2, fSmeG, COL_SLATE, 1.0, 1, YES, 0);
        drawText(ctx, cl[@"smeF32"],   CGRectGetMidX(smeBox), 34.0, fSmeG, COL_SLATE, 1.0, 1, YES, 0);

        // Clock domain note inside bottom of cluster box
        NSString *dom = (i == 0) ? @"Shared P clock" : @"Shared M clock";
        drawText(ctx, dom, x0 + boxW / 2.0, 19.5, fFoot, COL_SLATE, 0.9, 1, YES, 0);
    }

    drawText(ctx, @"Measured solo medians (GF/s = GFLOP/s; UI / Default); SVL = 64 B.",
             W / 2.0, 5.5, fFoot, COL_SLATE, 1.0, 1, YES, 0);

    CGPDFContextEndPage(ctx);
    CGPDFContextClose(ctx);
    CGContextRelease(ctx);
}

// ============================================================================
// CAL v2 FIGURE 2 (518 x 128 pt, full width): (a) FP64 Scaling  (b) FP32 Scaling  (c) Band Share
// ============================================================================
static void renderScaling2PanelFig(NSDictionary *data, NSString *outPath) {
    const CGFloat W = 518.0, H = 128.0;
    CGRect box = CGRectMake(0, 0, W, H);
    CGContextRef ctx = CGPDFContextCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:outPath], &box, NULL);
    CGPDFContextBeginPage(ctx, NULL);
    fillRectHex(ctx, box, 0xFFFFFF, 1.0);

    NSFont *fTitle = fontNamed(@"HelveticaNeue-Bold", 7.3);
    NSFont *fAxis  = fontNamed(@"HelveticaNeue", 6.6);
    NSFont *fTick  = fontNamed(@"HelveticaNeue", 6.1);
    NSFont *fAnnot = fontNamed(@"HelveticaNeue-Bold", 5.7);
    NSFont *fReg   = fontNamed(@"HelveticaNeue-Medium", 5.6);
    NSFont *fLeg   = fontNamed(@"HelveticaNeue", 5.7);

    NSArray *panels = @[
        @{@"key": @"FP64", @"title": @"(a) Pure-UI FP64 Scaling",
          @"ymax": @1160.0, @"yticks": @[@0, @250, @500, @750, @1000],
          @"ylabel": @"Throughput (GFLOP/s)"},
        @{@"key": @"FP32", @"title": @"(b) Pure-UI FP32 Scaling",
          @"ymax": @3850.0, @"yticks": @[@0, @1000, @2000, @3000],
          @"ylabel": @""}
    ];

    CGFloat plotY = 20.0, plotH = 91.0, plotW = 136.0;
    CGFloat xs[2] = {36.0, 202.0};

    for (int p = 0; p < 2; ++p) {
        NSDictionary *cfg = panels[p];
        NSDictionary *pdata = data[@"fig1"][cfg[@"key"]];
        CGFloat x0 = xs[p], y0 = plotY;
        double ymax = [cfg[@"ymax"] doubleValue];

        CGFloat (^mapX)(double) = ^CGFloat(double n) { return x0 + (n - 0.5) / 18.0 * plotW; };
        CGFloat (^mapY)(double) = ^CGFloat(double v) { return y0 + (v / ymax) * plotH; };

        fillRectHex(ctx, CGRectMake(mapX(6.5), y0, mapX(12.5) - mapX(6.5), plotH), COL_CREAM, 0.85);

        for (NSNumber *yt in cfg[@"yticks"]) {
            double v = yt.doubleValue;
            CGFloat yy = mapY(v);
            if (v > 0) drawLineSeg(ctx, x0, yy, x0 + plotW, yy, COL_GRID, 0.9, 0.5, YES);
            drawLineSeg(ctx, x0 - 2.0, yy, x0, yy, COL_AXIS, 1.0, 0.65, NO);
            drawText(ctx, fmtCommaInt(v), x0 - 3.5, yy, fTick, COL_AXIS, 1.0, 2, YES, 0);
        }

        double r1 = [pdata[@"r1"] doubleValue], r2 = [pdata[@"r2"] doubleValue], r3 = [pdata[@"r3"] doubleValue];
        drawLineSeg(ctx, x0, mapY(r1), x0 + plotW, mapY(r1), COL_NAVY, 0.24, 0.5, YES);
        drawLineSeg(ctx, x0, mapY(r2), x0 + plotW, mapY(r2), COL_NAVY, 0.24, 0.5, YES);
        drawLineSeg(ctx, x0, mapY(r3), x0 + plotW, mapY(r3), COL_NAVY, 0.24, 0.5, YES);

        drawLineSeg(ctx, mapX(6.5), y0, mapX(6.5), y0 + plotH, COL_SLATE, 0.6, 0.65, NO);
        drawLineSeg(ctx, mapX(12.5), y0, mapX(12.5), y0 + plotH, COL_SLATE, 0.6, 0.65, NO);

        drawText(ctx, @"\u2264 6",    (mapX(0.5) + mapX(6.5)) / 2.0,   y0 + plotH - 6.2, fReg, COL_SLATE, 1.0, 1, YES, 0);
        drawText(ctx, @"7\u201312",   (mapX(6.5) + mapX(12.5)) / 2.0,  y0 + plotH - 6.2, fReg, 0x9A5B00,  1.0, 1, YES, 0);
        drawText(ctx, @"\u2265 13",   (mapX(12.5) + mapX(18.5)) / 2.0, y0 + plotH - 6.2, fReg, COL_TEAL,  1.0, 1, YES, 0);

        NSArray *smeRows = pdata[@"sme"];
        NSArray *neonRows = pdata[@"neon"];

        for (int i = 0; i < 18; ++i) {
            CGFloat px = mapX(i + 1);
            NSArray *pts = smeRows[i][@"pts"];
            NSUInteger cnt = pts.count;
            CGFloat alpha = (cnt > 20) ? 0.20 : 0.28;
            CGFloat rad = (cnt > 20) ? 0.90 : 1.05;
            for (NSUInteger j = 0; j < cnt; ++j) {
                NSNumber *pt = pts[j];
                CGFloat jx = (cnt > 20) ? ((((int)((j * 37 + i * 13) % 11) - 5) / 5.0) * 1.15) : 0.0;
                fillCircle(ctx, px + jx, mapY(pt.doubleValue), rad, COL_NAVY, alpha);
            }
        }

        for (int b = 0; b < 2; ++b) {
            NSArray *rows = (b == 0) ? smeRows : neonRows;
            NSString *valKey = @"mean";
            uint32_t col = (b == 0) ? COL_NAVY : COL_VERMILION;
            CGContextSaveGState(ctx);
            CGColorRef sc = colorHex(col, 1.0);
            CGContextSetStrokeColorWithColor(ctx, sc);
            CGContextSetLineWidth(ctx, 1.25);
            CGContextBeginPath(ctx);
            for (int i = 0; i < 18; ++i) {
                NSNumber *v = rows[i][valKey] ?: rows[i][@"med"];
                CGFloat px = mapX(i + 1), py = mapY([v doubleValue]);
                if (i == 0) CGContextMoveToPoint(ctx, px, py); else CGContextAddLineToPoint(ctx, px, py);
            }
            CGContextStrokePath(ctx);
            CGColorRelease(sc);
            CGContextRestoreGState(ctx);
            for (int i = 0; i < 18; ++i) {
                NSNumber *v = rows[i][valKey] ?: rows[i][@"med"];
                fillCircle(ctx, mapX(i + 1), mapY([v doubleValue]), 1.55, col, 1.0);
            }
        }

        drawText(ctx, @"1c", mapX(0.9), mapY(r1) - 7.0, fAnnot, COL_NAVY, 0.9, 0, YES, 0);
        if (p == 0) {
            drawText(ctx, @"2c", mapX(0.9), mapY(r2) + 5.0, fAnnot, COL_NAVY, 0.9, 0, YES, 0);
            drawText(ctx, @"3c", mapX(0.9), mapY(r3) + 5.5, fAnnot, COL_NAVY, 0.9, 0, YES, 0);
        } else {
            drawText(ctx, @"2c", mapX(17.7), mapY(r2) + 5.0, fAnnot, COL_NAVY, 0.9, 2, YES, 0);
            drawText(ctx, @"3c", mapX(0.9), mapY(r3) + 5.5, fAnnot, COL_NAVY, 0.9, 0, YES, 0);
        }

        if (p == 0) {
            double crossY = [pdata[@"crossover_y"] doubleValue];
            fillCircle(ctx, mapX(14), mapY(crossY), 2.9, COL_VERMILION, 0.28);
            drawText(ctx, @"n=14", mapX(13.9), mapY(crossY) + 10.5, fAnnot, COL_VERMILION, 1.0, 2, YES, 0);
            drawLineSeg(ctx, mapX(13.3), mapY(crossY) + 7.5, mapX(13.9), mapY(crossY) + 2.8, COL_VERMILION, 0.75, 0.55, NO);
        }

        drawLineSeg(ctx, x0, y0, x0, y0 + plotH, COL_AXIS, 1.0, 0.75, NO);
        drawLineSeg(ctx, x0, y0, x0 + plotW, y0, COL_AXIS, 1.0, 0.75, NO);
        for (NSNumber *xt in @[@1, @6, @12, @14, @18]) {
            CGFloat px = mapX(xt.doubleValue);
            drawLineSeg(ctx, px, y0 - 2.0, px, y0, COL_AXIS, 1.0, 0.6, NO);
            drawText(ctx, xt.stringValue, px, y0 - 7.3, fTick, COL_AXIS, 1.0, 1, YES, 0);
        }

        CGRect legBox = CGRectMake(x0 + plotW - 62.0, y0 + 3.5, 59.0, 20.5);
        fillRectHex(ctx, legBox, 0xFFFFFF, 0.94);
        strokeRectHex(ctx, legBox, COL_CODEBDR, 1.0, 0.55);
        drawLineSeg(ctx, legBox.origin.x + 3.5, legBox.origin.y + 14.3, legBox.origin.x + 12.0, legBox.origin.y + 14.3, COL_NAVY, 1.0, 1.25, NO);
        fillCircle(ctx, legBox.origin.x + 7.75, legBox.origin.y + 14.3, 1.45, COL_NAVY, 1.0);
        drawText(ctx, @"SME (mean)", legBox.origin.x + 14.8, legBox.origin.y + 14.3, fLeg, COL_INK, 1.0, 0, YES, 0);
        drawLineSeg(ctx, legBox.origin.x + 3.5, legBox.origin.y + 6.1, legBox.origin.x + 12.0, legBox.origin.y + 6.1, COL_VERMILION, 1.0, 1.25, NO);
        fillCircle(ctx, legBox.origin.x + 7.75, legBox.origin.y + 6.1, 1.45, COL_VERMILION, 1.0);
        drawText(ctx, @"NEON (mean)", legBox.origin.x + 14.8, legBox.origin.y + 6.1, fLeg, COL_INK, 1.0, 0, YES, 0);

        drawText(ctx, cfg[@"title"], x0 + plotW / 2.0, y0 + plotH + 8.5, fTitle, COL_INK, 1.0, 1, YES, 0);
        drawText(ctx, @"UI Worker Threads (n)", x0 + plotW / 2.0, 5.8, fAxis, COL_INK, 1.0, 1, YES, 0);
        if ([cfg[@"ylabel"] length] > 0) {
            drawText(ctx, cfg[@"ylabel"], 9.2, y0 + plotH / 2.0, fAxis, COL_INK, 1.0, 1, YES, 90.0);
        }
    }

    // ---- Panel (c): Pure-SME Active-Cluster Band Share (100 trials / n) ----
    CGFloat rx0 = 373.0, ry0 = plotY, rw = 139.0, rh = 80.5;
    CGFloat (^rX)(double) = ^CGFloat(double n) { return rx0 + (n - 0.5) / 18.0 * rw; };
    CGFloat (^rY)(double) = ^CGFloat(double f) { return ry0 + f * rh; };

    for (int pct = 0; pct <= 100; pct += 25) {
        CGFloat yy = rY(pct / 100.0);
        if (pct > 0) drawLineSeg(ctx, rx0, yy, rx0 + rw, yy, COL_GRID, 0.9, 0.5, YES);
        drawLineSeg(ctx, rx0 - 2.0, yy, rx0, yy, COL_AXIS, 1.0, 0.6, NO);
        drawText(ctx, [NSString stringWithFormat:@"%d%%", pct], rx0 - 3.5, yy, fTick, COL_AXIS, 1.0, 2, YES, 0);
    }

    NSArray *phases = data[@"fig1"][@"phases"];
    CGFloat barW = (rw / 18.0) * 0.72;
    for (int i = 0; i < 18; ++i) {
        NSDictionary *row = phases[i];
        double f3 = [row[@"f3"] doubleValue], f2 = [row[@"f2"] doubleValue], f1 = [row[@"f1"] doubleValue];
        CGFloat cx = rX(i + 1), curY = ry0;
        if (f3 > 0) { CGFloat h = f3 * rh; fillRectHex(ctx, CGRectMake(cx - barW / 2.0, curY, barW, h), COL_TEAL, 0.90); curY += h; }
        if (f2 > 0) { CGFloat h = f2 * rh; fillRectHex(ctx, CGRectMake(cx - barW / 2.0, curY, barW, h), COL_AMBER, 0.88); curY += h; }
        if (f1 > 0) { CGFloat h = f1 * rh; fillRectHex(ctx, CGRectMake(cx - barW / 2.0, curY, barW, h), COL_VERMILION, 0.88); }
    }
    // Solid vertical dividers for the 6-core cluster capacity domains (1-6 | 7-12 | 13-18)
    drawLineSeg(ctx, rX(6.5), ry0, rX(6.5), ry0 + rh, COL_INK, 0.80, 0.85, NO);
    drawLineSeg(ctx, rX(12.5), ry0, rX(12.5), ry0 + rh, COL_INK, 0.85, 0.90, NO);

    // Bold dashed highlight box framing the sharp n=12 (100/100 2c) -> n=13 (100/100 3c) jump
    CGFloat bxLeft  = rX(12.0) - barW / 2.0 - 1.3;
    CGFloat bxRight = rX(13.0) + barW / 2.0 + 1.3;
    CGRect jumpBox = CGRectMake(bxLeft, ry0 - 1.1, bxRight - bxLeft, rh + 2.2);
    strokeDashedRectHex(ctx, jumpBox, COL_INK, 0.98, 1.25);

    NSFont *fAnnotSm = fontNamed(@"HelveticaNeue-Bold", 5.2);
    NSString *badge12 = data[@"fig1"][@"badge_n12"] ?: @"100/100 2c";
    NSString *badge13 = data[@"fig1"][@"badge_n13"] ?: @"600/600 3c";

    CGRect callBox = CGRectMake(rX(6.62), rY(0.66), 35.4, 16.0);
    fillRectHex(ctx, callBox, 0xFFFFFF, 0.96);
    strokeRectHex(ctx, callBox, COL_AMBER, 0.95, 0.75);
    drawText(ctx, @"n=12",  CGRectGetMidX(callBox), CGRectGetMidY(callBox) + 3.8, fAnnotSm, 0x9A5B00, 1.0, 1, YES, 0);
    drawText(ctx, badge12,  CGRectGetMidX(callBox), CGRectGetMidY(callBox) - 3.8, fAnnotSm, 0x9A5B00, 1.0, 1, YES, 0);
    drawLineSeg(ctx, CGRectGetMaxX(callBox), CGRectGetMidY(callBox), bxLeft - 0.5, CGRectGetMidY(callBox), 0x9A5B00, 0.95, 0.85, NO);

    CGRect call3 = CGRectMake(rX(13.84), rY(0.40), 35.6, 16.0);
    fillRectHex(ctx, call3, 0xFFFFFF, 0.96);
    strokeRectHex(ctx, call3, COL_TEAL, 0.95, 0.75);
    drawText(ctx, @"n \u2265 13", CGRectGetMidX(call3), CGRectGetMidY(call3) + 3.8, fAnnotSm, COL_TEAL, 1.0, 1, YES, 0);
    drawText(ctx, badge13,        CGRectGetMidX(call3), CGRectGetMidY(call3) - 3.8, fAnnotSm, COL_TEAL, 1.0, 1, YES, 0);
    drawLineSeg(ctx, bxRight + 0.5, CGRectGetMidY(call3), CGRectGetMinX(call3), CGRectGetMidY(call3), COL_TEAL, 0.95, 0.85, NO);

    CGFloat legY = ry0 + rh + 6.7;
    NSArray *legItems = @[
        @{@"col": @(COL_VERMILION), @"lbl": @"1c (P)",    @"x": @(rx0 + 2.0)},
        @{@"col": @(COL_AMBER),     @"lbl": @"2c (P+M)",  @"x": @(rx0 + 44.0)},
        @{@"col": @(COL_TEAL),      @"lbl": @"3c (P+2M)", @"x": @(rx0 + 91.0)},
    ];
    for (NSDictionary *li in legItems) {
        CGFloat lx = [li[@"x"] doubleValue];
        fillRectHex(ctx, CGRectMake(lx, legY - 2.2, 5.5, 4.4), [li[@"col"] unsignedIntValue], 0.9);
        drawText(ctx, li[@"lbl"], lx + 7.2, legY, fLeg, COL_INK, 1.0, 0, YES, 0);
    }

    drawLineSeg(ctx, rx0, ry0, rx0, ry0 + rh, COL_AXIS, 1.0, 0.75, NO);
    drawLineSeg(ctx, rx0, ry0, rx0 + rw, ry0, COL_AXIS, 1.0, 0.75, NO);
    for (NSNumber *xt in @[@1, @6, @12, @18]) {
        CGFloat px = rX(xt.doubleValue);
        drawLineSeg(ctx, px, ry0 - 2.0, px, ry0, COL_AXIS, 1.0, 0.6, NO);
        drawText(ctx, xt.stringValue, px, ry0 - 6.8, fTick, COL_AXIS, 1.0, 1, YES, 0);
    }
    drawText(ctx, @"(c) Active-Cluster Band Share", rx0 + rw / 2.0, plotY + plotH + 8.5, fTitle, COL_INK, 1.0, 1, YES, 0);
    drawText(ctx, @"UI SME Workers (n)", rx0 + rw / 2.0, 5.8, fAxis, COL_INK, 1.0, 1, YES, 0);
    drawText(ctx, @"Trial Share (%)", rx0 - 24.5, ry0 + rh / 2.0, fAxis, COL_INK, 1.0, 1, YES, 90.0);

    CGPDFContextEndPage(ctx);
    CGPDFContextClose(ctx);
    CGContextRelease(ctx);
}

// ============================================================================
// CAL v2 FIGURE 3 (252 x 96 pt, single-column side-by-side 1x2): FP64 & FP32 Static k=0..7 vs. SE
// Compact layout: legend in the bottom row, no x-axis title (an italic k marks the tick row).
// ============================================================================
static void renderHybridSelfElectFig(NSDictionary *data, NSString *outPath) {
    const CGFloat W = 252.0, H = 96.0;
    CGRect box = CGRectMake(0, 0, W, H);
    CGContextRef ctx = CGPDFContextCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:outPath], &box, NULL);
    CGPDFContextBeginPage(ctx, NULL);
    fillRectHex(ctx, box, 0xFFFFFF, 1.0);

    NSFont *fTitle = fontNamed(@"HelveticaNeue-Bold", 6.6);
    NSFont *fAxis  = fontNamed(@"HelveticaNeue", 6.2);
    NSFont *fTick  = fontNamed(@"HelveticaNeue", 5.4);
    NSFont *fTickB = fontNamed(@"HelveticaNeue-Bold", 5.5);
    NSFont *fTickI = fontNamed(@"HelveticaNeue-Italic", 5.4);
    NSFont *fAnnot = fontNamed(@"HelveticaNeue-Bold", 5.1);
    NSFont *fLeg   = fontNamed(@"HelveticaNeue", 5.4);

    // Compact centered legend in the bottom row (replaces the former x-axis title)
    CGFloat legY = 4.5;
    fillRectHex(ctx, CGRectMake(19.0, legY - 2.0, 5.2, 4.0), COL_NAVY, 0.88);
    drawText(ctx, @"SME", 26.0, legY, fLeg, COL_INK, 1.0, 0, YES, 0);

    fillRectHex(ctx, CGRectMake(47.0, legY - 2.0, 5.2, 4.0), COL_VERMILION, 0.85);
    drawText(ctx, @"NEON", 54.0, legY, fLeg, COL_INK, 1.0, 0, YES, 0);

    drawLineSeg(ctx, 79.0, legY, 88.0, legY, COL_AMBER, 1.0, 1.2, NO);
    fillCircle(ctx, 83.5, legY, 1.5, 0xFFFFFF, 1.0);
    fillCircle(ctx, 83.5, legY, 1.05, COL_AMBER, 1.0);
    drawText(ctx, @"Random model", 90.5, legY, fLeg, COL_INK, 1.0, 0, YES, 0);

    drawLineSeg(ctx, 146.5, legY, 156.5, legY, COL_TEAL, 0.95, 1.0, YES);
    drawText(ctx, @"Pinned 3+15 ceiling", 159.0, legY, fLeg, COL_INK, 1.0, 0, YES, 0);

    NSArray *panels = @[
        @{@"key": @"FP64", @"title": @"(a) FP64 Hybrid",
          @"ymax": @2120.0, @"yticks": @[@0, @800, @1600],
          @"x0": @30.5},
        @{@"key": @"FP32", @"title": @"(b) FP32 Hybrid",
          @"ymax": @6350.0, @"yticks": @[@0, @2500, @5000],
          @"x0": @151.5}
    ];

    CGFloat y0 = 17.5, plotW = 97.5, plotH = 64.0;

    for (int p = 0; p < 2; ++p) {
        NSDictionary *cfg = panels[p];
        NSDictionary *hdata = data[@"fig3"][cfg[@"key"]];
        CGFloat x0 = [cfg[@"x0"] doubleValue];
        double ymax = [cfg[@"ymax"] doubleValue];
        CGFloat (^mapX)(double) = ^CGFloat(double u) { return x0 + (u + 0.55) / 10.0 * plotW; };
        CGFloat (^mapY)(double) = ^CGFloat(double v) { return y0 + (v / ymax) * plotH; };

        CGFloat divX = mapX(7.62);
        CGFloat seX  = mapX(8.58);
        double pinned = [hdata[@"pinned_ceiling"] doubleValue];
        CGFloat yPin = mapY(pinned);

        // Subtle teal backdrop behind SE column, bounded cleanly by the ceiling line
        fillRectHex(ctx, CGRectMake(divX, y0, x0 + plotW - divX, yPin - y0), 0xEBF7F6, 0.72);

        for (NSNumber *yt in cfg[@"yticks"]) {
            double v = yt.doubleValue;
            CGFloat yy = mapY(v);
            if (v > 0) drawLineSeg(ctx, x0, yy, x0 + plotW, yy, COL_GRID, 0.9, 0.45, YES);
            drawLineSeg(ctx, x0 - 1.8, yy, x0, yy, COL_AXIS, 1.0, 0.55, NO);
            drawText(ctx, fmtCommaInt(v), x0 - 2.8, yy, fTick, COL_AXIS, 1.0, 2, YES, 0);
        }

        // Dashed vertical divider stops at ceiling line so top gap labels stay unobstructed
        drawLineSeg(ctx, divX, y0, divX, yPin, COL_TEAL, 0.55, 0.7, YES);

        CGFloat barW = 6.3;
        for (NSDictionary *bar in hdata[@"bars"]) {
            int k = [bar[@"k"] intValue];
            double tot = [bar[@"total_med"] doubleValue];
            double q1  = [bar[@"total_q1"] doubleValue];
            double q3  = [bar[@"total_q3"] doubleValue];
            double neonPart = [bar[@"neon_scaled"] doubleValue];
            double smePart  = tot - neonPart;
            CGFloat cx = mapX(k), yN = mapY(neonPart), yT = mapY(tot);
            if (neonPart > 0) fillRectHex(ctx, CGRectMake(cx - barW / 2.0, y0, barW, yN - y0), COL_VERMILION, 0.85);
            if (smePart > 0)  fillRectHex(ctx, CGRectMake(cx - barW / 2.0, yN, barW, yT - yN), COL_NAVY, 0.88);
            CGFloat yQ1 = mapY(q1), yQ3 = mapY(q3);
            drawLineSeg(ctx, cx, yQ1, cx, yQ3, COL_INK, 0.95, 0.6, NO);
            drawLineSeg(ctx, cx - 1.4, yQ1, cx + 1.4, yQ1, COL_INK, 0.95, 0.6, NO);
            drawLineSeg(ctx, cx - 1.4, yQ3, cx + 1.4, yQ3, COL_INK, 0.95, 0.6, NO);
        }

        // Self-elect (SE) stacked bar
        NSDictionary *se = hdata[@"self_elect"];
        double seTot = [se[@"total_med"] doubleValue];
        double seQ1  = [se[@"total_q1"] doubleValue];
        double seQ3  = [se[@"total_q3"] doubleValue];
        double seNeon = [se[@"neon_scaled"] doubleValue];
        CGFloat seYN = mapY(seNeon), seYT = mapY(seTot);
        CGFloat seW = 7.2;
        fillRectHex(ctx, CGRectMake(seX - seW / 2.0, y0, seW, seYN - y0), COL_VERMILION, 0.92);
        fillRectHex(ctx, CGRectMake(seX - seW / 2.0, seYN, seW, seYT - seYN), COL_NAVY, 0.95);
        strokeRectHex(ctx, CGRectMake(seX - seW / 2.0, y0, seW, seYT - y0), COL_TEAL, 0.95, 0.8);
        CGFloat seYQ1 = mapY(seQ1), seYQ3 = mapY(seQ3);
        drawLineSeg(ctx, seX, seYQ1, seX, seYQ3, COL_INK, 0.95, 0.65, NO);
        drawLineSeg(ctx, seX - 1.5, seYQ1, seX + 1.5, seYQ1, COL_INK, 0.95, 0.65, NO);
        drawLineSeg(ctx, seX - 1.5, seYQ3, seX + 1.5, seYQ3, COL_INK, 0.95, 0.65, NO);

        // Pinned 3+15 analytical ceiling
        drawLineSeg(ctx, x0, yPin, x0 + plotW, yPin, COL_TEAL, 0.95, 0.9, YES);
        drawText(ctx, fmtCommaInt(round(pinned)), x0 + 1.5, yPin + 5.2, fAnnot, COL_TEAL, 1.0, 0, YES, 0);

        // Random-placement analytical curve across static k=0..7
        NSArray *curve = hdata[@"curve"];
        CGContextSaveGState(ctx);
        CGColorRef mc = colorHex(COL_AMBER, 1.0);
        CGContextSetStrokeColorWithColor(ctx, mc);
        CGContextSetLineWidth(ctx, 1.15);
        CGContextBeginPath(ctx);
        int maxC = MIN((int)curve.count, 8);
        for (int i = 0; i < maxC; ++i) {
            CGFloat px = mapX(i), py = mapY([curve[i] doubleValue]);
            if (i == 0) CGContextMoveToPoint(ctx, px, py); else CGContextAddLineToPoint(ctx, px, py);
        }
        CGContextStrokePath(ctx);
        CGColorRelease(mc);
        CGContextRestoreGState(ctx);
        for (int i = 0; i < maxC; ++i) {
            CGFloat px = mapX(i), py = mapY([curve[i] doubleValue]);
            fillCircle(ctx, px, py, 1.45, 0xFFFFFF, 1.0);
            fillCircle(ctx, px, py, 1.0, COL_AMBER, 1.0);
        }

        // Static best shortfall bracket vs ceiling
        int bestK = [hdata[@"best_k"] intValue];
        double bestObs = [hdata[@"best_obs"] doubleValue];
        double staticDef = (1.0 - bestObs / pinned) * 100.0;
        CGFloat bx = mapX(bestK), yB = mapY(bestObs) + 1.3;
        drawLineSeg(ctx, bx, yB, bx, yPin, COL_SLATE, 0.92, 0.7, NO);
        drawLineSeg(ctx, bx - 1.5, yB, bx + 1.5, yB, COL_SLATE, 0.92, 0.7, NO);
        drawLineSeg(ctx, bx - 1.5, yPin, bx + 1.5, yPin, COL_SLATE, 0.92, 0.7, NO);
        drawText(ctx, [NSString stringWithFormat:@"\u2212%.1f%%", staticDef],
                 bx, yPin + 5.2, fAnnot, COL_SLATE, 1.0, 1, YES, 0);

        // Self-elect (SE) gap badge centered cleanly above SE bar in unobstructed top band
        double seDef = (1.0 - seTot / pinned) * 100.0;
        drawText(ctx, [NSString stringWithFormat:@"\u2212%.1f%%", seDef],
                 seX, yPin + 5.2, fAnnot, COL_TEAL, 1.0, 1, YES, 0);

        drawLineSeg(ctx, x0, y0, x0, y0 + plotH, COL_AXIS, 1.0, 0.65, NO);
        drawLineSeg(ctx, x0, y0, x0 + plotW, y0, COL_AXIS, 1.0, 0.65, NO);

        for (int xt = 0; xt <= 7; ++xt) {
            CGFloat px = mapX(xt);
            drawLineSeg(ctx, px, y0 - 1.6, px, y0, COL_AXIS, 1.0, 0.5, NO);
            drawText(ctx, [NSString stringWithFormat:@"%d", xt], px, y0 - 6.3, fTick, COL_AXIS, 1.0, 1, YES, 0);
        }
        drawLineSeg(ctx, seX, y0 - 1.6, seX, y0, COL_TEAL, 1.0, 0.65, NO);
        drawText(ctx, @"Claim", seX, y0 - 6.3, fTickB, COL_TEAL, 1.0, 1, YES, 0);
        drawText(ctx, @"k", x0 - 2.8, y0 - 6.3, fTickI, COL_AXIS, 1.0, 2, YES, 0);

        drawText(ctx, cfg[@"title"], x0 + plotW / 2.0, y0 + plotH + 7.2, fTitle, COL_INK, 1.0, 1, YES, 0);
    }

    // Shared Y-axis label (x-axis: static SME workers k, defined in the caption)
    drawText(ctx, @"Throughput (GF/s)", 6.2, y0 + plotH / 2.0, fAxis, COL_INK, 1.0, 1, YES, 90.0);

    CGPDFContextEndPage(ctx);
    CGPDFContextClose(ctx);
    CGContextRelease(ctx);
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "Usage: %s <spec.json>\n", argv[0]);
            return 2;
        }
        NSData *raw = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]];
        if (!raw) { fprintf(stderr, "Failed to read spec JSON\n"); return 1; }
        NSError *err = nil;
        NSDictionary *spec = [NSJSONSerialization JSONObjectWithData:raw options:0 error:&err];
        if (!spec || err) { fprintf(stderr, "Invalid spec JSON\n"); return 1; }
        NSDictionary *figs = spec[@"figures"];
        NSDictionary *paths = spec[@"paths"];
        if (paths[@"fig1"]) renderFig1(figs, paths[@"fig1"]);
        if (paths[@"fig2"]) renderFig2(figs, paths[@"fig2"]);
        if (paths[@"fig1_topology"]) renderTopologyFig(figs, paths[@"fig1_topology"]);
        if (paths[@"fig2_scaling_placement"]) renderScaling2PanelFig(figs, paths[@"fig2_scaling_placement"]);
        if (paths[@"fig3_hybrid_selfelect"]) renderHybridSelfElectFig(figs, paths[@"fig3_hybrid_selfelect"]);
        printf("Rendered vector figures successfully.\n");
    }
    return 0;
}
