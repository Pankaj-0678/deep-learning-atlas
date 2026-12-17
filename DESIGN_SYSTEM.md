# Reader and lab design

Use the shared tokens in `app/globals.css` and the layout rules in `app/reader.css`. Content should remain readable with the light and dark palettes and with larger lesson text. Inter is the interface face, Georgia the display face and JetBrains Mono the code and numerical face. Mathematical expressions use KaTeX.

- Use `--text` for primary information, `--muted` for support, `--line` for boundaries, and `--panel` and `--soft` for grouping. The accent identifies links and current selections. Lab figures also use `--curve` and `--second`. Pair color with text, patterns, values or symbols.
- Keep prose in the main reading column. Use level-two headings, short section names, equations with symbol definitions and native tables with headers. Wide expressions and code must scroll in their own region. Check long labels at 360 pixels.
- Reuse controls in `components/labs/ui.tsx`. Sliders need named units or a definition nearby. Preserve keyboard navigation and visible focus. Include a deterministic reset and let the learner advance a calculation manually. Use a table or an explicit numeric equivalent for plotted information.
- Prefer a worked comparison to an ornamental graphic. Label illustrative data and explain the effect of the selected control. Use small examples where all terms can be checked by hand.
- Check representative layouts at 360, 390, 768, 1024, 1440 and 1920 pixels. Test keyboard access, reduced motion and print independently. A viewport width assertion alone cannot establish accessibility.
