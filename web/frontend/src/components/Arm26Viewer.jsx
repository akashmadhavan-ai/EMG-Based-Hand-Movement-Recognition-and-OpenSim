import { useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Grid, Environment } from '@react-three/drei';
import * as THREE from 'three';

function forceToColor(forceN, baseHex, hotHex) {
  const t = Math.min(Math.max(forceN / 850, 0), 1);
  return new THREE.Color(baseHex).lerp(new THREE.Color(hotHex), t);
}

function ArmRig({ frame }) {
  const forearmRef = useRef();
  const bicRef = useRef();
  const triRef = useRef();

  const angleRad = THREE.MathUtils.degToRad(frame?.elbow_angle_deg ?? 15);
  const bicForce = frame?.bic_long_force_N ?? 0;
  const triForce = frame?.tri_long_force_N ?? 0;

  useFrame(() => {
    if (forearmRef.current) {
      // Smoothly rotate forearm around the elbow pivot (0 deg = straight down, 145 deg = flexed)
      forearmRef.current.rotation.z = THREE.MathUtils.lerp(
        forearmRef.current.rotation.z,
        angleRad,
        0.25
      );
    }
    if (bicRef.current) {
      const bulge = 1 + Math.min(bicForce / 1400, 0.45);
      bicRef.current.scale.set(bulge, 1, bulge);
      bicRef.current.material.color.copy(forceToColor(bicForce, '#2563eb', '#ef4444'));
    }
    if (triRef.current) {
      const bulge = 1 + Math.min(triForce / 1400, 0.45);
      triRef.current.scale.set(bulge, 1, bulge);
      triRef.current.material.color.copy(forceToColor(triForce, '#059669', '#f59e0b'));
    }
  });

  return (
    <group position={[0, 1.4, 0]}>
      {/* Shoulder pivot */}
      <mesh position={[0, 0, 0]}>
        <sphereGeometry args={[0.24, 32, 32]} />
        <meshStandardMaterial color="#cbd5e1" metalness={0.4} roughness={0.3} />
      </mesh>

      {/* Humerus (Upper Arm) */}
      <mesh position={[0, -1.1, 0]}>
        <cylinderGeometry args={[0.13, 0.11, 2.2, 24]} />
        <meshStandardMaterial color="#e2e8f0" roughness={0.5} />
      </mesh>

      {/* BIClong Muscle (Anterior) */}
      <mesh ref={bicRef} position={[0.22, -1.05, 0]}>
        <capsuleGeometry args={[0.11, 1.15, 12, 24]} />
        <meshStandardMaterial color="#2563eb" roughness={0.4} />
      </mesh>

      {/* TRIlong Muscle (Posterior) */}
      <mesh ref={triRef} position={[-0.22, -1.05, 0]}>
        <capsuleGeometry args={[0.1, 1.15, 12, 24]} />
        <meshStandardMaterial color="#059669" roughness={0.4} />
      </mesh>

      {/* Elbow Joint Pivot & Forearm */}
      <group position={[0, -2.2, 0]} ref={forearmRef}>
        <mesh>
          <sphereGeometry args={[0.19, 32, 32]} />
          <meshStandardMaterial color="#94a3b8" metalness={0.5} roughness={0.25} />
        </mesh>

        {/* Forearm (Radius/Ulna) */}
        <mesh position={[0, -0.95, 0]}>
          <cylinderGeometry args={[0.1, 0.08, 1.9, 24]} />
          <meshStandardMaterial color="#cbd5e1" roughness={0.5} />
        </mesh>

        {/* Hand marker */}
        <mesh position={[0, -2.05, 0]}>
          <boxGeometry args={[0.22, 0.34, 0.1]} />
          <meshStandardMaterial color="#64748b" roughness={0.4} />
        </mesh>
      </group>
    </group>
  );
}

export default function Arm26Viewer({ frame }) {
  return (
    <div style={{ width: '100%', height: '480px', borderRadius: '12px', overflow: 'hidden', background: '#0f172a' }}>
      <Canvas camera={{ position: [4.2, 0.2, 5.2], fov: 42 }}>
        <ambientLight intensity={0.7} />
        <directionalLight position={[5, 8, 5]} intensity={1.1} />
        <directionalLight position={[-4, -3, -4]} intensity={0.4} />
        <ArmRig frame={frame} />
        <Grid position={[0, -3.2, 0]} args={[12, 12]} cellColor="#334155" sectionColor="#475569" />
        <OrbitControls makeDefault />
        <Environment preset="studio" />
      </Canvas>
    </div>
  );
}