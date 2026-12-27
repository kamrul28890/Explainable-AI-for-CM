-- Pandoc filter: study2_report.md -> LaTeX body for the typeset report (see build.sh).
-- Drops the md front matter and rules, wraps the abstract, numbers sections from LaTeX,
-- swaps the [fig] placeholders for real figures, sizes tables, and colours the open markers.
local str = pandoc.utils.stringify

local function fig(file, cap, label, width)
  return pandoc.RawBlock("latex", string.format(
    "\\begin{figure}[tbp]\\centering\n\\includegraphics[width=%s]{%s}\n\\caption{%s}\\label{fig:%s}\n\\end{figure}",
    width or "\\linewidth", file, cap, label))
end

local F = {
  worked = fig("figures/worked_example.png",
    "The worked example: image 0000102, rule\\_1 (PPE). Left, the photograph as the model sees it. Middle, the " ..
    "human-annotated region and reason, the yardstick for correctness (M7). Right, the masking test behind " ..
    "descriptive accuracy (M1): the stated region is blacked out and the question asked again. A YES that turns " ..
    "into NO means the region mattered, but only if such flips are more common than the artefact floor.",
    "worked"),
  pipeline = pandoc.RawBlock("latex", "\\input{pipeline.tex}"),
  examples = fig("figures/fig_examples.pdf",
    "Four GLM-4.1V explanations, one per rule. Solid blue: annotated (human) box; dashed orange: the box GLM " ..
    "stated. Titles give the correctness verdict and IoU with the annotation; below each image, the human reason " ..
    "and GLM's. The two left panels are correct. The two right panels name the right hazard in a plausible " ..
    "sentence but box the wrong place (IoU 0.00), the most common failure in \\S\\ref{sec:correct}.",
    "examples"),
  data = fig("figures/fig_data.pdf",
    "The data. (a) Violating images per rule over all 10,013 images: PPE dominates, plant proximity has 70. " ..
    "(b) The annotators' own grade: 47\\% of images are ``poor info''. (c) The two sample strata are matched on " ..
    "scene metadata (illumination shown; largest divergence on any cell 1.5\\%). (d) Annotated hazards are small: " ..
    "median box 0.8 to 1.4\\% of the image for PPE, fall and plant, 16.4\\% for the long edges of rule\\_3 " ..
    "(box = interquartile range, whiskers = 1.5\\,IQR).",
    "data"),
  verdicts = fig("figures/fig_verdicts.pdf",
    "Verdict accuracy. (a) Sensitivity (1,327 should-be-YES pairs) against specificity (2,555 should-be-NO pairs), pooled over rules; " ..
    "grey lines mark equal balanced accuracy. Almost every model sits in the top-left corner: the YES bias. Only " ..
    "GLM-4.1V and LLaVA-1.5 reach 50\\% specificity. (b) Sensitivity per rule, with the number of violating pairs " ..
    "under each column. Plant proximity separates models most; 4-bit quantisation drops the 7B model from 81\\% " ..
    "to 26\\% on it.",
    "verdicts"),
  correct = fig("figures/fig_correct.pdf",
    "Correctness (M7), pooled over rules (per-rule and macro values in Section~\\ref{sec:correct}), on YES answers to hazard questions whose rule has an annotated box (n = 651 to 1,324 per " ..
    "model; LLaVA-OneVision, n = 46, omitted). (a) The three components and their conjunction. The hazard type is " ..
    "named in 81 to 99\\% of explanations; in most models the box fails most often. Below the dotted line: appendix " ..
    "tiers. (b) Explanations score higher on ``poor info'' images than on ``rich info'' ones in every box model.",
    "correct"),
  faith = fig("figures/fig_faith.pdf",
    "Faithfulness. (a) Flip rate (YES$\\to$NO) after blacking out the stated region, against the artefact floor " ..
    "(NO$\\to$YES under the same edit), with 95\\% bootstrap intervals, pooled over rules; no model clears its floor by the rule specified in advance (GLM-4.1V misses by 1.2 points, but its flips exceed the floor by 14.5 points [1.7, 26.5] in a direct difference test). (b) Attention-region agreement: share " ..
    "of stated regions whose attention mass beats their area share, as specified in advance and with attention-sink " ..
    "cells removed (no sink probe for GLM and Gemma). (c) Every scored explanation classed by correctness (M7) and " ..
    "black-out faithfulness (M1); the number is the correct-and-faithful share.",
    "faith"),
  stab = fig("figures/fig_stab.pdf",
    "(a) Stability (M3): share of 800 rows (Molmo 432) whose verdict is unanimous over five replies sampled at " ..
    "T = 0.7, split by the greedy verdict. NO answers are less stable in almost every model. LLaVA-OneVision is " ..
    "absent: its run was halted by the quality guard. (b) Efficiency (M4): seconds per answer on one A40 " ..
    "(Qwen2.5-VL 32B on two), median and 90th percentile.",
    "stab"),
  robust = fig("figures/fig_robust.pdf",
    "Robustness (M5). (a) Share of verdicts unchanged under each perturbation ($\\approx$1,600 rows per cell; " ..
    "Llama 1,556, Molmo 831). Blur is the hardest for every model except Molmo. (b) Survival on baseline-YES rows minus survival " ..
    "on baseline-NO rows, in points. Blue: the perturbation pushes answers towards YES (Molmo keeps every YES under " ..
    "blur and loses every NO); red: towards NO (blur mostly removes evidence). Bottom block: appendix tiers.",
    "robust"),
  qwen = fig("figures/fig_qwen.pdf",
    "The Qwen ladder. Dark blue: Qwen2.5-VL at 3B, 7B and 32B (bfloat16); light blue: the 7B in 4-bit; green: " ..
    "newer generations (Qwen3-VL 8B, Qwen3.5 9B). Scale and generation raise explanation correctness and " ..
    "stability; quantisation leaves them almost unchanged but cuts plant-proximity sensitivity from 81\\% to 26\\%.",
    "qwen"),
}

-- [fig] placeholder number in the md -> figures that replace it
local BY_NUMBER = {
  ["1"] = {"worked"}, ["2"] = {"pipeline"}, ["3"] = {"examples", "data"},
  ["5"] = {"verdicts"}, ["6"] = {"correct"}, ["7"] = {"faith"}, ["8"] = {"robust"},
}
-- figures with no placeholder in the md go right after these section headings
local AFTER_HEADER = {["Stability (M3)"] = "stab", ["Scale, generation and precision (the Qwen ladder)"] = "qwen"}
local LABEL = {["Correctness (M7): is the explanation true?"] = "sec:correct"}
local NOT_CAPTION = {["Data insights."] = true}  -- lead-ins that head the bullets, not the table
local UNNUMBERED = {["Executive summary"] = true, ["Glossary"] = true, ["References"] = true,
  ["Appendices"] = true}

local SUMMARY = pandoc.RawBlock("latex", [[
The full table, every metric for all 14 tiers with symbols for not-applicable and small-n values, is
the summary table on page~\pageref{tab:summary} (\texttt{report/model\_summary\_table.pdf}, generated 2026-12-19).
\afterpage{\begin{landscape}\centering
\includegraphics[width=\linewidth,page=1,trim=28 120 28 68,clip]{../model_summary_table.pdf}
\captionsetup{type=table}\caption*{Summary table: every metric for every tier (its Table~1, main roster; its Table~2,
Qwen appendix). --- not applicable to the tier; $\cdot$ not computed; $\dagger$ fewer than 50 rows behind the value.
Column definitions as in \S3.8.}\phantomsection\label{tab:summary}
\end{landscape}}]])

local function latex_escape(s)
  return (s:gsub("([&%%#_{}$])", "\\%1"))
end

-- size a pipe table: natural columns when it fits, else widths from content; numbers right-aligned
local BUDGET = 112  -- characters per line at \footnotesize on this text width
local function longest_word(s)
  local m = 0
  for w in s:gmatch("%S+") do m = math.max(m, utf8.len(w) or #w) end
  return m
end

local function inline_tex(inl)
  local blk = pandoc.Plain(inl):walk({Code = Code, Strong = Strong})
  return (pandoc.write(pandoc.Pandoc({blk}), "latex"):gsub("%s+$", ""))
end

-- cap: lead-in inlines used as caption (or nil); note: the table's footnote paragraph (or nil)
local function table_block(tbl, cap, note, here)
  local n = #tbl.colspecs
  local body_max, head_word, head_len, numeric, filled = {}, {}, {}, {}, {}
  for j = 1, n do body_max[j], head_word[j], head_len[j], numeric[j], filled[j] = 0, 0, 0, 0, 0 end
  for _, row in ipairs(tbl.head.rows) do
    for j, cell in ipairs(row.cells) do
      if j <= n then
        local s = str(cell.contents)
        head_word[j] = math.max(head_word[j], longest_word(s))
        head_len[j] = math.max(head_len[j], utf8.len(s) or #s)
      end
    end
  end
  for _, b in ipairs(tbl.bodies) do
    for _, row in ipairs(b.body) do
      for j, cell in ipairs(row.cells) do
        if j <= n then
          local s = str(cell.contents)
          body_max[j] = math.max(body_max[j], utf8.len(s) or #s)
          head_word[j] = math.max(head_word[j], longest_word(s))  -- now: longest word in the column
          if s ~= "" and s ~= "n/a" and s ~= "—" and s ~= "halted" and s ~= "·" then
            filled[j] = filled[j] + 1
            if s:match("^%-?%d") and (utf8.len(s) or #s) <= 16 then numeric[j] = numeric[j] + 1 end
          end
        end
      end
    end
  end
  local total, floor, extra, fsum, esum = 0, {}, {}, 0, 0
  for j = 1, n do
    total = total + math.max(body_max[j], head_len[j]) + 2  -- natural columns never wrap the header
    floor[j] = math.max(head_word[j], 3) + 1                -- never narrower than its longest word
    extra[j] = math.max(body_max[j] - floor[j], 0) ^ 0.85   -- the rest shared by how much text is left
    fsum, esum = fsum + floor[j], esum + extra[j]
  end
  local fits = total <= BUDGET
  local colspecs = {}
  for j = 1, n do
    local align = tbl.colspecs[j][1]
    if j > 1 and filled[j] > 0 and numeric[j] / filled[j] >= 0.6 then align = "AlignRight" end
    local width = nil
    if not fits then
      local spare = math.max(BUDGET - 2 * n - fsum, 0)
      width = floor[j] + (esum > 0 and spare * extra[j] / esum or 0)
    end
    colspecs[j] = {align, width}
  end
  if not fits then
    local sum = 0
    for j = 1, n do sum = sum + colspecs[j][2] end
    for j = 1, n do colspecs[j][2] = colspecs[j][2] / sum end
  end
  tbl.colspecs = colspecs
  tbl = tbl:walk({Code = Code, Strong = Strong})  -- after measuring: raw inlines stringify to ""
  -- typeset as a plain tabular: the tables are short, and longtable beside top floats overfills pages
  local tex = pandoc.write(pandoc.Pandoc({tbl}), "latex")
  tex = tex:gsub("\\def\\LTcaptype{none}[^\n]*\n", "")
  tex = tex:gsub("\\begin{longtable}%[%]", "\\begin{tabular}", 1)
  tex = tex:gsub("\\bottomrule\\noalign{}\n\\endlastfoot\n", "")
  tex = tex:gsub("\\end(%a*head)\n", ""):gsub("\\end(%a*foot)\n", "")
  tex = tex:gsub("\\end{longtable}", "\\bottomrule\\noalign{}\n\\end{tabular}")
  assert(not tex:find("longtable"), "table conversion left longtable markup:\n" .. tex)
  -- a float, so a table that does not fit moves on and the text fills the page
  return pandoc.RawBlock("latex", "\\begin{table}" .. (here and "[H]" or "[htbp]") .. "\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}" ..
    "\\renewcommand{\\arraystretch}{1.07}\n" ..
    (cap and ("\\caption{" .. inline_tex(cap) .. "}\n") or "") .. tex ..
    (note and ("\n\\par\\smallskip\\raggedright\\scriptsize " .. inline_tex(note.content) .. "\n") or "") ..
    "\\end{table}")
end

-- open markers such as **[cite ...]**, **[?]**, **[TODO]** stay visible, in colour
function Strong(el)
  local s = str(el)
  if s:match("^%[") and s:match("%]$") then
    return pandoc.RawInline("latex", "\\marker{" .. latex_escape(s) .. "}")
  end
end

-- inline code: escape, and let long paths and flags break after _ / = . ,
local TT = {["\\"] = "\\textbackslash{}", ["{"] = "\\{", ["}"] = "\\}", ["&"] = "\\&", ["%"] = "\\%",
  ["#"] = "\\#", ["$"] = "\\$", ["~"] = "\\textasciitilde{}", ["^"] = "\\textasciicircum{}",
  ["<"] = "\\textless{}", [">"] = "\\textgreater{}", ["_"] = "\\_\\allowbreak{}",
  ["/"] = "/\\allowbreak{}", ["="] = "=\\allowbreak{}", ["."] = ".\\allowbreak{}", [","] = ",\\allowbreak{}"}
function Code(el)
  return pandoc.RawInline("latex", "\\texttt{" .. el.text:gsub("[\\{}&%%#$~^<>_/=.,]", TT) .. "}")
end

local function starts_fig(blk)
  return blk.t == "Para" and str(blk):match("^%[fig%]")
end

function Pandoc(doc)
  local out = pandoc.List()
  local in_abstract, started = false, false
  local draft
  local open = false  -- the title block explains the open markers only if the text has any
  doc:walk({Strong = function(el)
    local s = str(el)
    open = open or s:match("^%[cite") or s:match("^%[%?%]") or s:match("^%[TODO")
  end})
  local i = 0
  while i < #doc.blocks do
    i = i + 1
    local blk = doc.blocks[i]
    if blk.t == "Header" and blk.level == 1 then
      doc.meta.title = pandoc.MetaInlines(blk.content)
    elseif blk.t == "Header" and blk.level == 3 and not started then
      doc.meta.subtitle = pandoc.MetaInlines(blk.content)
    elseif blk.t == "Header" and str(blk) == "Abstract" then
      started, in_abstract = true, true
      out:insert(pandoc.RawBlock("latex", "\\begin{abstract}"))
    elseif not started then
      -- md front matter (draft line, marker legend): carried by the title block instead
      draft = draft or str(blk):match("^Draft v[%d.]+, %d+%-%d+%-%d+")
    elseif blk.t == "HorizontalRule" then
      if in_abstract then
        out:insert(pandoc.RawBlock("latex", "\\end{abstract}"))
        in_abstract = false
      end
    elseif blk.t == "Header" then
      local text = str(blk):gsub("^%d+%.%d*%s*", "")
      local inl = blk.content
      while #inl > 0 and (inl[1].t == "Space" or (inl[1].t == "Str" and inl[1].text:match("^%d+%.%d*$"))) do
        inl:remove(1)
      end
      blk.content = inl
      blk.level = blk.level - 1
      if UNNUMBERED[text] then blk.classes:insert("unnumbered") end
      if LABEL[text] then blk.identifier = LABEL[text] end
      out:insert(blk)
      if AFTER_HEADER[text] then out:insert(F[AFTER_HEADER[text]]) end
    elseif blk.t == "CodeBlock" and blk.text:match("^%s*ConstructionSite") then
      -- ASCII pipeline sketch: replaced by the TikZ figure at its [fig] marker
    elseif starts_fig(blk) then
      local num = str(blk):match("Figure (%d+)%.")
      for _, key in ipairs(BY_NUMBER[num] or {}) do out:insert(F[key]) end
    elseif blk.t == "Para" and str(blk):match("^The full table") then
      out:insert(SUMMARY)
    elseif blk.t == "Table" then
      local cap, note = nil, nil
      local prev, nxt = out[#out], doc.blocks[i + 1]
      if prev and prev.t == "Para" and prev.content[1].t == "Strong" and #str(prev) < 160
         and not NOT_CAPTION[str(prev)] then
        cap = pandoc.Inlines(prev.content[1].content)
        for k = 2, #prev.content do cap:insert(prev.content[k]) end
        out:remove(#out)
      end
      if nxt and nxt.t == "Para" then
        local t = str(nxt)
        if t:match("^†") or t:match("^n [=≈]") or t:match("^Rows:") or t:match("^·") or t:match("^%*") then
          note = nxt
          i = i + 1
        end
      end
      -- straight after a heading: pinned, so the heading never sits alone at a page foot
      out:insert(table_block(blk, cap, note, prev and prev.t == "Header" and not cap))
    else
      out:insert(blk)
    end
  end
  doc.blocks = out
  local version, y, m, d = assert(draft, "no 'Draft vX, YYYY-MM-DD' line above the abstract"):match("^(Draft v[%d.]+), (%d+)%-(%d+)%-(%d+)")
  local month = ({"January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December"})[tonumber(m)]
  doc.meta.date = pandoc.MetaInlines({pandoc.Str(string.format("%s · %d %s %s · for the advisor and committee",
    version, tonumber(d), month, y))})
  if open then
    doc.meta.date:insert(pandoc.RawInline("latex", "\\hfill Open items: \\marker{[cite]} reference to add " ..
      "\\;\\marker{[?]} author's decision \\;\\marker{[TODO]} analysis to add"))
  end
  doc.blocks:insert(1, pandoc.RawBlock("latex", string.format("\\gdef\\draftlabel{%s, %s %s}", version, month, y)))
  return doc
end

return {{Pandoc = Pandoc}, {Strong = Strong, Code = Code}}
