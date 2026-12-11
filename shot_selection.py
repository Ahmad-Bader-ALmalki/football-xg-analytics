"""Resolve Plotly selection events to the original filtered shot row."""
def selected_shot(event, data):
    points=event.get('selection', {}).get('points', []) if event else []
    for point in reversed(points):
        custom=point.get('customdata')
        if not isinstance(custom,(list,tuple)) or not custom:
            continue
        try:
            row_id=int(custom[0])
        except (TypeError,ValueError):
            continue
        if row_id in data.index:
            return data.loc[row_id]
    return None
