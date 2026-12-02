import { describe, expect, it } from 'vitest';
import { OrthographicCamera, Vector3 } from 'three';
import { barUnit, cameraFit, cellBuckets, cellCenter, horizontalSpread, initialCameraPosition, mainPlot, signedHeight } from '../components/micro/replay/replayGeometry';

describe('三维回放数据实例', () => {
  it('分开绘制特殊值后，拾取索引仍指向原切片', () => {
    const values = Float32Array.of(-2, -Infinity, 0, Infinity, NaN, 3, -Infinity);
    const groups = cellBuckets(values);
    expect(groups).toEqual({finite: [0,2,5], masked: [1,6], otherSpecial: [3,4]});
    expect(groups.masked.map(i=>values[i])).toEqual([-Infinity,-Infinity]);
  });
  it('共用纵轴时保持符号、缩放比例和零平面', () => {
    expect(signedHeight(-8,8)).toBe(-barUnit);
    expect(signedHeight(-2,8)).toBe(signedHeight(-8,8)/4);
    expect(signedHeight(0,8)).toBe(0);
    expect(signedHeight(-Infinity,8)).toBe(0);
    expect(signedHeight(0,0)).toBe(0);
  });
  it('同一输出网格中的行沿深度、列沿横轴排列', () => {
    const a = cellCenter(mainPlot,1,2,5,6), b = cellCenter(mainPlot,3,2,5,6);
    const c = cellCenter(mainPlot,1,4,5,6);
    expect(b[0]).toBe(a[0]); expect(b[2]).toBeGreaterThan(a[2]);
    expect(c[2]).toBe(a[2]); expect(c[0]).toBeGreaterThan(a[0]);
  });
  it('复位视角容纳左后输入的满高概率柱及其相反角的负柱', () => {
    for (const [width,height] of [[1330,323],[800,350],[340,270]]) {
      const camera = new OrthographicCamera(-width/2,width/2,height/2,-height/2,.05,100);
      camera.position.set(...initialCameraPosition); camera.lookAt(0,0,0);
      camera.zoom = cameraFit(width,height); camera.updateProjectionMatrix(); camera.updateMatrixWorld();
      for (const sign of [-1,1]) {
        const corner = new Vector3(3.65*horizontalSpread(width,height)*sign,-barUnit*sign,1.95*sign).project(camera);
        expect(Math.abs(corner.x)).toBeLessThan(1);
        expect(Math.abs(corner.y)).toBeLessThan(1);
      }
    }
  });
});
