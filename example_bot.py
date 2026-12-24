"""Пример: Python управляет синими, красные остаются на стандартном рандоме игры."""
import math
import random

from neurobattle import Game


def setup(game):
    game.map.setSize(2000, 1200)
    game.admin.resetBattle()


def drive_tank(unit, api):
    """Экипаж: водитель ведёт гусеницы, наводчик вращает башню и стреляет."""
    enemy = api.getNearestVisibleEnemy()
    if unit.vehicleSeat == "gunner":
        if enemy:
            angle = api.angleTo(enemy)
            error = math.remainder(angle - api.getVehicleStatus().turretAngle, math.tau)
            if abs(error) < 0.12:
                api.shoot(angle)
            else:
                api.aimAt(angle)
        else:
            api.aimAt(unit.angle + 0.5)  # осматриваемся
    elif enemy and api.distanceTo(enemy) < 260:
        api.turnTo(api.angleTo(enemy))
    elif enemy:
        api.moveTo(enemy.x, enemy.y)
    else:
        patrol(unit, api, look_ahead=64)


def patrol(unit, api, look_ahead=32):
    """Едем или идём прямо, у стен и иногда просто так меняем направление."""
    if ("dir" not in unit.memory or random.random() < 0.02
            or api.isBlockedAhead(unit.memory["dir"], look_ahead)):
        unit.memory["dir"] = random.uniform(-math.pi, math.pi)
    api.move(unit.memory["dir"], 0.8)


def update(unit, api):
    if unit.vehicleId is not None:
        drive_tank(unit, api)
        return

    if unit.role == "medic":
        wounded = [u for u in api.getVisibleAllies() if u.hp < u.maxHp]
        if wounded:
            patient = min(wounded, key=api.distanceTo)
            if api.distanceTo(patient) > 130:
                api.moveTo(patient.x, patient.y)
            api.heal(patient)
            return
    else:
        tank = api.getNearestVehicle(500)
        if tank:
            api.moveTo(tank.x, tank.y)
            api.enterVehicle(tank)  # сработает, когда подойдём вплотную
            return
        enemy = api.getNearestVisibleEnemy()
        if enemy:
            if api.distanceTo(enemy) > 170:
                api.moveTo(enemy.x, enemy.y)
            else:
                api.turnTo(api.angleTo(enemy))
            api.shoot(api.angleTo(enemy))
            return

    patrol(unit, api)


if __name__ == "__main__":
    Game().run(blue=update, on_start=setup)
