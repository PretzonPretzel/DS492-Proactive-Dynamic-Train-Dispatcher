"""Flatland 4.3 compatibility for the removed manual-specification factory.

Same rail_spec format as the legacy Flatland function: rows of (basic tile index,
clockwise rotation in degrees). Returns a modern RailGridTransitionMap generator.
"""
from flatland.envs.grid.rail_env_grid import RailEnvTransitions
from flatland.envs.rail_grid_transition_map import RailGridTransitionMap


def rail_from_manual_specifications_generator(rail_spec):
    trans = RailEnvTransitions()
    if not rail_spec or not rail_spec[0]:
        raise ValueError('Manual rail specification is empty')
    width,height = len(rail_spec[0]),len(rail_spec)
    if any(len(row)!=width for row in rail_spec):
        raise ValueError('Manual rail specification must be rectangular')
    for row in rail_spec:
        for tile,rotation in row:
            if not isinstance(tile,int) or not 0<=tile<len(trans.transition_list):
                raise ValueError('Invalid manual tile index')
            if rotation not in (0,90,180,270):
                raise ValueError('Rotation must be 0, 90, 180 or 270 degrees')
    # Snapshot caller data so later edits cannot silently change this generator.
    spec = tuple(tuple(tuple(cell) for cell in row) for row in rail_spec)
    def generator(width_unused,height_unused,num_agents,num_resets=0,np_random=None):
        rail = RailGridTransitionMap(width,height)
        for r,row in enumerate(spec):
            for c,(tile,rotation) in enumerate(row):
                rail.grid[r,c] = trans.rotate_transition(trans.transition_list[tile],rotation)
        return rail,None
    return generator
