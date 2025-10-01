"""
CausalWorld: 2D physics-based environment for evaluating causal reasoning.
Includes prediction, intervention, and counterfactual tasks.
"""

import torch
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util
from typing import Dict, List, Tuple, Optional, Any
import random
import json
import os
from dataclasses import dataclass
from enum import Enum
import cv2
from PIL import Image
import argparse

class TaskType(Enum):
    PREDICTION = "prediction"
    INTERVENTION = "intervention"
    COUNTERFACTUAL = "counterfactual"

class ObjectType(Enum):
    BALL = "ball"
    BLOCK = "block"
    RAMP = "ramp"
    TARGET = "target"

@dataclass
class PhysicsObject:
    """Represents a physics object in the world."""
    object_type: ObjectType
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    mass: float
    size: float
    color: Tuple[int, int, int]
    elasticity: float
    friction: float
    body: Optional[pymunk.Body] = None
    shape: Optional[pymunk.Shape] = None

@dataclass
class Task:
    """Represents a task in CausalWorld."""
    task_type: TaskType
    initial_state: Dict[str, Any]
    question: str
    answer: float
    objects: List[PhysicsObject]
    intervention: Optional[Dict[str, Any]] = None

class CausalWorld:
    """
    2D physics-based environment for causal reasoning evaluation.
    
    Args:
        world_size: (width, height) of the world
        gravity: Gravity acceleration
        time_step: Physics time step
        num_objects_range: Range of number of objects per scene
        task_types: List of task types to generate
        render: Whether to enable rendering
    """
    
    def __init__(
        self,
        world_size: Tuple[int, int] = (800, 600),
        gravity: Tuple[float, float] = (0, -981),
        time_step: float = 1/60,
        num_objects_range: Tuple[int, int] = (3, 8),
        task_types: List[str] = ['prediction', 'intervention', 'counterfactual'],
        render: bool = False,
        seed: Optional[int] = None
    ):
        self.world_size = world_size
        self.gravity = gravity
        self.time_step = time_step
        self.num_objects_range = num_objects_range
        self.task_types = [TaskType(t) for t in task_types]
        self.render_enabled = render
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        
        # Initialize physics space
        self.space = pymunk.Space()
        self.space.gravity = gravity
        
        # Initialize rendering if enabled
        if render:
            pygame.init()
            self.screen = pygame.display.set_mode(world_size)
            pygame.display.set_caption("CausalWorld")
            self.clock = pygame.time.Clock()
            self.draw_options = pymunk.pygame_util.DrawOptions(self.screen)
        
        # Object templates
        self.object_templates = {
            ObjectType.BALL: {
                'mass_range': (0.5, 2.0),
                'size_range': (10, 30),
                'colors': [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)],
                'elasticity_range': (0.7, 0.95),
                'friction_range': (0.1, 0.3)
            },
            ObjectType.BLOCK: {
                'mass_range': (1.0, 5.0),
                'size_range': (20, 50),
                'colors': [(139, 69, 19), (160, 82, 45), (210, 180, 140)],
                'elasticity_range': (0.3, 0.6),
                'friction_range': (0.5, 0.9)
            },
            ObjectType.RAMP: {
                'mass_range': (float('inf'), float('inf')),  # Static objects
                'size_range': (100, 200),
                'colors': [(105, 105, 105), (169, 169, 169)],
                'elasticity_range': (0.5, 0.7),
                'friction_range': (0.7, 1.0)
            }
        }
        
    def create_random_object(self, object_type: ObjectType, position: Optional[Tuple[float, float]] = None) -> PhysicsObject:
        """Create a random physics object of the specified type."""
        template = self.object_templates[object_type]
        
        # Random properties
        mass = np.random.uniform(*template['mass_range']) if template['mass_range'][0] != float('inf') else float('inf')
        size = np.random.uniform(*template['size_range'])
        color = random.choice(template['colors'])
        elasticity = np.random.uniform(*template['elasticity_range'])
        friction = np.random.uniform(*template['friction_range'])
        
        # Random position if not specified
        if position is None:
            margin = size + 50
            position = (
                np.random.uniform(margin, self.world_size[0] - margin),
                np.random.uniform(margin, self.world_size[1] - margin)
            )
        
        # Create physics body and shape
        if mass == float('inf'):
            body = pymunk.Body(body_type=pymunk.Body.STATIC)
        else:
            body = pymunk.Body()
        
        body.position = position
        
        if object_type == ObjectType.BALL:
            shape = pymunk.Circle(body, size)
        elif object_type in [ObjectType.BLOCK, ObjectType.TARGET]:
            shape = pymunk.Poly.create_box(body, (size, size))
        elif object_type == ObjectType.RAMP:
            # Create triangular ramp
            vertices = [(0, 0), (size, 0), (0, size/2)]
            shape = pymunk.Poly(body, vertices)
        
        if mass != float('inf'):
            shape.mass = mass
        shape.elasticity = elasticity
        shape.friction = friction
        
        # Add to physics space
        self.space.add(body, shape)
        
        return PhysicsObject(
            object_type=object_type,
            position=position,
            velocity=(0, 0),
            mass=mass,
            size=size,
            color=color,
            elasticity=elasticity,
            friction=friction,
            body=body,
            shape=shape
        )
    
    def generate_scene(self) -> List[PhysicsObject]:
        """Generate a random scene with multiple objects."""
        self.reset_world()
        
        num_objects = np.random.randint(*self.num_objects_range)
        objects = []
        
        # Always include at least one ball
        ball = self.create_random_object(
            ObjectType.BALL, 
            position=(np.random.uniform(100, 300), np.random.uniform(300, 500))
        )
        objects.append(ball)
        
        # Add a ramp or block as an obstacle
        if np.random.random() > 0.5:
            ramp = self.create_random_object(
                ObjectType.RAMP, 
                position=(np.random.uniform(350, 600), np.random.uniform(200, 400))
            )
            objects.append(ramp)
        else:
            block = self.create_random_object(
                ObjectType.BLOCK,
                position=(np.random.uniform(400, 600), np.random.uniform(200, 400))
            )
            objects.append(block)
        
        # Add remaining objects
        for _ in range(max(0, num_objects - 2)):
            obj_type = np.random.choice([ObjectType.BALL, ObjectType.BLOCK])
            obj = self.create_random_object(obj_type)
            objects.append(obj)
        
        return objects
    
    def simulate(self, steps: int = 300, record_states: bool = True) -> List[Dict[str, Any]]:
        """Simulate physics for specified number of steps."""
        states = []
        
        for step in range(steps):
            if record_states:
                # Record current state
                state = {
                    'step': step,
                    'time': step * self.time_step,
                    'objects': []
                }
                
                for body in self.space.bodies:
                    if hasattr(body, 'position'):
                        state['objects'].append({
                            'position': tuple(body.position),
                            'velocity': tuple(body.velocity) if hasattr(body, 'velocity') else (0, 0),
                            'angle': body.angle if hasattr(body, 'angle') else 0
                        })
                
                states.append(state)
            
            # Step physics
            self.space.step(self.time_step)
            
            # Render if enabled
            if self.render_enabled:
                self.render()
        
        return states
    
    def generate_prediction_task(self, objects: List[PhysicsObject]) -> Task:
        """Generate a prediction task."""
        # Simulate to get ground truth
        states = self.simulate(steps=300)
        
        # Choose target object (prefer moving objects)
        moving_objects = [i for i, obj in enumerate(objects) if obj.mass != float('inf')]
        if moving_objects:
            target_idx = np.random.choice(moving_objects)
        else:
            target_idx = 0
        
        target_obj = objects[target_idx]
        
        if states and len(states) > 0:
            final_state = states[-1]
            if target_idx < len(final_state['objects']):
                answer = final_state['objects'][target_idx]['position'][0]  # Final x-position
            else:
                answer = target_obj.position[0]  # Fallback to initial position
        else:
            answer = target_obj.position[0]
        
        question = f"What will be the final x-position of the {target_obj.object_type.value}?"
        
        return Task(
            task_type=TaskType.PREDICTION,
            initial_state=self.get_current_state(objects),
            question=question,
            answer=answer,
            objects=objects.copy()
        )
    
    def generate_intervention_task(self, objects: List[PhysicsObject]) -> Task:
        """Generate an intervention task."""
        # Choose a random object to intervene on
        target_obj = np.random.choice(objects)
        target_idx = objects.index(target_obj)
        
        # Define intervention (e.g., double the mass)
        original_mass = target_obj.mass
        if original_mass != float('inf'):
            intervention_value = original_mass * 2
            intervention = {
                'object_id': target_idx,
                'property': 'mass',
                'original_value': original_mass,
                'new_value': intervention_value
            }
            
            # Apply intervention
            target_obj.shape.mass = intervention_value
            target_obj.mass = intervention_value
            
            # Simulate with intervention
            states = self.simulate(steps=300)
            
            # Get answer
            if states and target_idx < len(states[-1]['objects']):
                answer = states[-1]['objects'][target_idx]['position'][0]
            else:
                answer = target_obj.position[0]
            
            # Reset to original state
            target_obj.shape.mass = original_mass
            target_obj.mass = original_mass
        else:
            # For static objects, use position change
            original_pos = target_obj.position
            new_pos = (original_pos[0] + 50, original_pos[1])
            
            intervention = {
                'object_id': target_idx,
                'property': 'position',
                'original_value': original_pos,
                'new_value': new_pos
            }
            
            # Apply intervention
            target_obj.body.position = new_pos
            target_obj.position = new_pos
            
            states = self.simulate(steps=300)
            
            # Answer is effect on first moving object
            moving_objects = [i for i, obj in enumerate(objects) if obj.mass != float('inf')]
            if moving_objects and states:
                answer_idx = moving_objects[0]
                if answer_idx < len(states[-1]['objects']):
                    answer = states[-1]['objects'][answer_idx]['position'][0]
                else:
                    answer = objects[answer_idx].position[0]
            else:
                answer = 0.0
            
            # Reset position
            target_obj.body.position = original_pos
            target_obj.position = original_pos
        
        question = f"What would happen if we changed the {target_obj.object_type.value}'s {intervention['property']}?"
        
        return Task(
            task_type=TaskType.INTERVENTION,
            initial_state=self.get_current_state(objects),
            question=question,
            answer=answer,
            objects=objects.copy(),
            intervention=intervention
        )
    
    def generate_counterfactual_task(self, objects: List[PhysicsObject]) -> Task:
        """Generate a counterfactual reasoning task."""
        # First, run normal simulation
        normal_states = self.simulate(steps=300)
        
        # Get initial result
        if normal_states:
            normal_final = normal_states[-1]['objects'][0]['position'][0]
        else:
            normal_final = objects[0].position[0]
        
        # Modify scene (remove an object) and simulate
        removed_obj = None
        if len(objects) > 1:
            removed_obj = objects.pop()
            self.space.remove(removed_obj.body, removed_obj.shape)
        
        counterfactual_states = self.simulate(steps=300)
        
        if counterfactual_states:
            counterfactual_final = counterfactual_states[-1]['objects'][0]['position'][0]
        else:
            counterfactual_final = objects[0].position[0]
        
        answer = counterfactual_final
        
        if removed_obj:
            question = f"Where would the first object end up if the {removed_obj.object_type.value} wasn't there?"
            
            # Add the object back for consistency
            objects.append(removed_obj)
            self.space.add(removed_obj.body, removed_obj.shape)
        else:
            question = "What would happen in a counterfactual scenario?"
        
        return Task(
            task_type=TaskType.COUNTERFACTUAL,
            initial_state=self.get_current_state(objects),
            question=question,
            answer=answer,
            objects=objects.copy()
        )
    
    def generate_task(self, task_type: Optional[TaskType] = None) -> Task:
        """Generate a random task of the specified type."""
        if task_type is None:
            task_type = np.random.choice(self.task_types)
        
        # Generate scene
        objects = self.generate_scene()
        
        # Generate task based on type
        try:
            if task_type == TaskType.PREDICTION:
                return self.generate_prediction_task(objects)
            elif task_type == TaskType.INTERVENTION:
                return self.generate_intervention_task(objects)
            elif task_type == TaskType.COUNTERFACTUAL:
                return self.generate_counterfactual_task(objects)
            else:
                return self.generate_prediction_task(objects)  # Default fallback
        except Exception as e:
            print(f"Error generating {task_type} task: {e}")
            return self.generate_prediction_task(objects)  # Fallback to prediction
    
    def generate_dataset(self, num_tasks: int, output_dir: str) -> List[Task]:
        """Generate a dataset of tasks and save to disk."""
        os.makedirs(output_dir, exist_ok=True)
        
        tasks = []
        task_data = []
        
        print(f"Generating {num_tasks} tasks...")
        
        for i in range(num_tasks):
            if i % 100 == 0:
                print(f"Generated {i}/{num_tasks} tasks")
                
            try:
                task = self.generate_task()
                tasks.append(task)
                
                # Convert task to serializable format
                task_dict = {
                    'id': i,
                    'task_type': task.task_type.value,
                    'question': task.question,
                    'answer': task.answer,
                    'initial_state': task.initial_state,
                    'intervention': task.intervention,
                    'image_path': f"task_{i:06d}.png"
                }
                task_data.append(task_dict)
                
                # Save scene image if rendering enabled
                if self.render_enabled:
                    try:
                        scene_image = self.render_scene_to_image()
                        if scene_image is not None:
                            cv2.imwrite(os.path.join(output_dir, f"task_{i:06d}.png"), scene_image)
                    except Exception as e:
                        print(f"Failed to save image for task {i}: {e}")
                        
            except Exception as e:
                print(f"Failed to generate task {i}: {e}")
                continue
        
        # Save metadata
        with open(os.path.join(output_dir, 'tasks.json'), 'w') as f:
            json.dump(task_data, f, indent=2)
        
        print(f"Successfully generated {len(tasks)} tasks")
        return tasks
    
    def get_current_state(self, objects: List[PhysicsObject]) -> Dict[str, Any]:
        """Get current state of all objects."""
        state = {
            'objects': [],
            'world_size': self.world_size,
            'gravity': self.gravity
        }
        
        for obj in objects:
            state['objects'].append({
                'type': obj.object_type.value,
                'position': obj.position,
                'velocity': obj.velocity,
                'mass': obj.mass,
                'size': obj.size,
                'color': obj.color,
                'elasticity': obj.elasticity,
                'friction': obj.friction
            })
        
        return state
    
    def reset_world(self):
        """Reset the physics world."""
        # Remove all bodies and shapes
        for body in list(self.space.bodies):
            shapes_to_remove = list(body.shapes)
            for shape in shapes_to_remove:
                self.space.remove(body, shape)
    
    def render(self):
        """Render the current state."""
        if not self.render_enabled:
            return
            
        try:
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
            
            self.screen.fill((255, 255, 255))  # White background
            self.space.debug_draw(self.draw_options)
            pygame.display.flip()
            self.clock.tick(60)
        except Exception as e:
            print(f"Rendering error: {e}")
    
    def render_scene_to_image(self) -> Optional[np.ndarray]:
        """Render current scene to numpy array."""
        if not self.render_enabled:
            return None
            
        try:
            self.render()
            
            # Convert pygame surface to numpy array
            img_str = pygame.image.tostring(self.screen, 'RGB')
            img_array = np.frombuffer(img_str, dtype=np.uint8)
            img_array = img_array.reshape((*self.world_size[::-1], 3))
            
            return img_array
        except Exception as e:
            print(f"Failed to render scene to image: {e}")
            return None
    
    def close(self):
        """Clean up resources."""
        if self.render_enabled:
            try:
                pygame.quit()
            except:
                pass


def generate_datasets(
    num_train: int = 1000, 
    num_val: int = 200, 
    num_test: int = 200,
    output_base_dir: str = "data"
):
    """Generate train/val/test datasets."""
    
    print("Initializing CausalWorld environment...")
    env = CausalWorld(render=True, seed=42)
    
    try:
        print("Generating training dataset...")
        train_tasks = env.generate_dataset(num_train, os.path.join(output_base_dir, "train"))
        
        print("Generating validation dataset...")
        val_tasks = env.generate_dataset(num_val, os.path.join(output_base_dir, "val"))
        
        print("Generating test dataset...")
        test_tasks = env.generate_dataset(num_test, os.path.join(output_base_dir, "test"))
        
        print(f"Dataset generation complete!")
        print(f"Training tasks: {len(train_tasks)}")
        print(f"Validation tasks: {len(val_tasks)}")
        print(f"Test tasks: {len(test_tasks)}")
        
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate CausalWorld datasets')
    parser.add_argument('--num_train', type=int, default=1000, help='Number of training tasks')
    parser.add_argument('--num_val', type=int, default=200, help='Number of validation tasks')
    parser.add_argument('--num_test', type=int, default=200, help='Number of test tasks')
    parser.add_argument('--output_dir', type=str, default='data', help='Output directory')
    
    args = parser.parse_args()
    
    generate_datasets(
        num_train=args.num_train,
        num_val=args.num_val, 
        num_test=args.num_test,
        output_base_dir=args.output_dir
    )
