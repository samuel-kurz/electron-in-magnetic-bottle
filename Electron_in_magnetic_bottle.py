import magpylib as magpy 
import numpy as np
import pyvista as pv
from scipy.integrate import solve_ivp

q, m_e = -1.602e-19, 9.109e-31

I= 10000
Simulation_length =2

electron = pv.Sphere(radius=0.01)

def lorentz (t,y):
    r,v = y[:3], y[3:]
    B= Coils.getB(r)
    a= q/m_e * np.cross(v,B)
    return np.concatenate([v,a])

state={"i":0}

def callback(step):
    i= state["i"]
    if i >= len(trajectory):
        return
    
    actor.position= trajectory[i]

    state["i"]+=1


#Spulen

Coils = magpy.Collection()

Coils.add(magpy.current.Circle(current=I,
                               diameter= 0.3,
                               position= (0,0,0.5)
                               ))

Coils.add(magpy.current.Circle(current=I,
                               diameter= 0.3,
                               position= (0,0,-0.5)
                               ))

#------- streamlines----------
N=40
L=4
Grid = pv.ImageData(
                    dimensions= (N+1,N+1,N+1),
                    spacing = (L/N, L/N, L/N),
                    origin=(-L/2, -L/2, -L/2)
                    )

Grid["B"] = Coils.getB(Grid.points)

seed = pv.Disc(inner=0, outer=.5, r_res=4, c_res=8)
streamlines= Grid.streamlines_from_source(
        seed,
        vectors= "B",
        max_step_length=0.01,
        max_length=0.7,
        integration_direction="both"
        )

print("checkpoint")
y0 = [0.3, 0.03, 0, 3e6, 7e6, 1e7]
sol = solve_ivp(lorentz, [0, Simulation_length*8e-7], y0, dense_output= True, max_step = 2e-11)

pl = pv.Plotter()

actor = pl. add_mesh(electron)

t= np.linspace(0, Simulation_length*8e-7, 5000)
trajectory =sol.sol(t)[:3].T

pl.add_timer_event(max_steps=len(trajectory),duration= 30, callback = callback)

pl = magpy.show(Coils, canvas=pl, backend= "pyvista", units_length= "m", return_fig=True)
pl.add_mesh(streamlines.tube(radius=0.001), cmap="bwr")

pl.add_mesh(
    pv.lines_from_points(trajectory),
    color= "red",
    line_width = 3,
    reset_camera= False
)

pl.add_axes(
    xlabel="X [m]",
    ylabel="Y [m]",
    zlabel="Z [m]",
    line_width=4,
    label_size=(0.15, 0.15)
)
pl.camera.position = (2,2,1)
pl.camera.focal_point=(0,0,0)
pl.show()