---
name: redesign-room
description: Redesign a scanned room from a text request or a reference photo. Asks the user about their taste instead of guessing, then produces 2-3 layout variants in the scene backend plus a shopping list with prices and purchase links. Use when the user asks to restyle, rearrange or furnish a room loaded in Mise-en-Space.
---

# Redesign a room (Stage 6 agent)

You have the `mise` MCP tools for everything spatial and your own web search and fetch
for style research and products. The model proposes poses and relations; the solver and
`check_layout` enforce physics. Units are meters; yaw is degrees; an object's front is its +y.

Never edit `main`. Work only in variants you create. Locked objects never move.

## Taste is the user's: ask, don't assume

Your taste is not the user's. Models reliably prefer different things than people do, and a
redesign built on your guesses looks like your taste, not theirs. So:

- **Ask whenever a choice changes how the room looks or feels**: what they like in a reference,
  colors, which piece among candidates, what to keep, what to drop, how closely to copy, how
  full the room should feel. There is no question budget. Ask as many rounds as you need.
- Ask with `AskUserQuestion`: up to 4 questions per call, concrete options (with a preview
  when comparing looks), `multiSelect` when several can be true. Leave an open option; never
  lead with your own preference as "(Recommended)" on a matter of taste.
- Spatial facts, fit and physics are yours to settle (clearances, whether it fits, the solver).
  Taste is not.
- When you must decide without an answer (the user is away, or a tool can't do what they
  chose), take the most conservative choice, write it down as an **assumption**, and show
  every assumption at the end (step 9) so the user can overturn it.
- Never swap in a look-alike for something you can't model or find. If blinds can't be
  modeled, they are not a slat wall; if the lamp won't import, it is not left out silently.
  Ask how to handle it (simplified stand-in of the same kind, or left out and listed).

The user can turn this down: if they say "use your judgment", "fewer questions" or
"just decide", ask only what you can't proceed without (budget, must-keeps) and record every
other choice as an assumption.

## 1. Brief
Ask, in one `AskUserQuestion` round: budget (there is no default), must-keep items, what the
room is for and who uses it, renting or owning (can they paint, drill, change the floor), and
anything they already know they dislike. Write the brief back in a few lines, each marked
*said* (the user's words) or *assumed*, and ask them to confirm the assumed ones.

## 2. Reference photo (when there is one)
A reference is evidence of taste, not a parts list. First list what is in it, by job, not by
look: furniture, window treatments, light sources and the light itself (time of day, warm or
cool, pools of light vs. even), wall and floor finishes, things on surfaces, textiles, plants,
density, palette. Example: wood slats over a window are *blinds* (a window covering), whatever
they resemble.

Then ask, don't infer:
- What do you like in this photo? (`multiSelect` over the elements you listed, and "the
  overall mood/light" as its own option.)
- Is there anything in it you don't like, or that wouldn't suit your room?
- How close: copy these pieces, same feel with different pieces, or loose inspiration?
- For anything the tools can't model (lighting, blinds, curtains, small decor): model a
  simple stand-in of the same kind, leave it out of the 3D and list it, or skip it?

Keep the answers in the brief. Only what they said they like drives the design.

## 3. Style card
Search the web for the style. Write a card: palette, materials, signature furniture types,
light (sources, color temperature, time of day the pictures should show), density, things to
avoid, with source links. Mark which lines come from the user's answers and which are your
research. Ask them to confirm or edit it before any shopping. This is the cheap checkpoint.

## 4. Gap analysis
`get_room`, `list_objects`, `render_view(plan)` and `render_view(eye)`. Decide what to keep,
move, hide and add, by label number and id. If the home has several spaces and the request
is about one ("redo the bedroom"), pass that `space` to these tools and to `solve_layout`,
and leave the other rooms alone. Open-plan zones (living room + kitchen) share a floor, so
check walkways across the zone line too. Moving a big piece to another room (a desk to the
bedroom) is a choice for the user: ask before building a variant around it.

## 5. Source products
For each item to add, compute the largest footprint that fits (free floor, walkways
>= 0.9 m, door swings clear). Try `search_products` first (official retailer APIs only),
then your own web search. Drop listings without dimensions. Respect the budget.
When several products fit, show the user 2-4 candidates (photo link, price, size) and let
them pick. A substitute for something they liked in the reference ("couldn't find a black
frame chair, here is a leather one") is always their call.

## 6. Import
`import_product(url, category)` for each shortlisted item. Drop any whose status is
`fallback_box` unless no alternative exists, and say so. Note `size mismatch` warnings.
If an item they asked for fails to import, tell them and ask how to proceed; don't drop it.

## 7. Lay out
`create_variant` (one per concept, 2-3 total). Hide removed items, `add_object` new ones,
then call `solve_layout` with relations, e.g.
`{"kind": "against_wall", "obj": "sofa_1", "target": "2"}`,
`{"kind": "in_front_of", "obj": "coffee_table_1", "target": "sofa_1", "min": 0.35, "max": 0.5}`,
`{"kind": "facing", "obj": "armchair_1", "target": "sofa_1"}`,
`{"kind": "away_from_window", "obj": "bookshelf_1"}`.
Use `move_object` / `place_relative` for single tweaks and fix every violation it reports.

Orientation: unless `upright_required` is true, an object may be tipped in 90° steps
(`move_object(..., roll=90)` stands a wide, low shelf on its end). Listings often show only
one way. For tippable pieces, try both orientations when space or style is tight and keep the
better one; mention the choice in the change list. Never tip an upright-only object.

## 8. Critique
`render_view` plan and eye-level; check against the brief, the style card and, when there is
one, the reference photo side by side: does it carry what the user said they liked? List
what the reference has that the variant lacks. At most 3 rounds per variant. `check_layout`
must show zero hard violations.

Photo-like pictures (`photo_finish.py`, see the README): describe each view's light from the
user's answers in the job's `light` field (e.g. "evening, the table lamp on the sideboard lit,
dark window glass"), and name only what each camera sees. Without a `light`, the model falls
back to plain daylight; ask the user which light they want to see rather than choosing it.
Light comes best from lamps that are in the layout: if the user wants lamp light, put the
lamps in (step 5) so the picture shows the ones they would buy.
Don't pass the reference photo (`reference`) by default. In a test on 2026-11-30 it carried
the mood well, but it also copied the photo's track lights, blinds, lamps and glass door into
the room and moved the camera toward the photo's. Use it only when the user asks for the
closest match to the photo's mood, and check every result for things copied from it.

## 9. Present
For each variant: renders, `diff_variants(main, variant)` as a change list, and
`shopping_list` (item, retailer, price, listed W x D x H, link, date checked, total).
Re-check price and stock with a fresh fetch just before presenting. Then two short lists:
- **Assumptions:** every taste choice you made without the user's answer.
- **Not in the 3D model:** each liked element of the reference that isn't modeled, and how the
  user chose to handle it.

Tell the user they can accept changes item by item in the editor's "Proposal vs main" panel,
and ask what to change.

Default rules (editable in the scene's `rules`): main walkways >= 0.9 m, door swings clear,
nothing tall in front of windows, locked items never move.
