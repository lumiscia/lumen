---
"@lumiscia/lumen-preview": minor
"@lumiscia/lumen-shared": minor
"@lumiscia/lumen-types": minor
---

`text_width(node(id), text)` and `text_height(node(id), text)` measure `text` as if it were the content of a `text` or `text_2d` node, with all the node's other params, so a caption's highlight can follow the words said so far without a hidden text node for each prefix: `=text_width(node(0), 'Good morning,')`. The text can be any string expression. Spans style parts of the node's own content, so the text takes the node's params alone. `textWidth(title, "Good")` and `textHeight(title, "Good")` in `@lumiscia/lumen-shared` build them, and take the second argument only with a node.
