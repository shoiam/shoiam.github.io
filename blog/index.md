---
title: Blog
---

# Blog

{% assign posts = site.pages | sort: "name" | reverse %}
{% for post in posts %}{% if post.dir == "/blog/" and post.name != "index.md" %}
- [{{ post.title }}]({{ post.url }}) ({{ post.name | slice: 0, 10 }})
{% endif %}{% endfor %}
